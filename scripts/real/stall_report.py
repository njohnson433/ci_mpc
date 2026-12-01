#!/usr/bin/env python3
"""Per-push stall report for a robot pinpush run (2026-12-01): outcome, timing, switches, where the tip sat in C3
(behind / side / front of the pin w.r.t. the goal, gap), whether the plans reach the REAL (tracked) or only the forecast
pin, the knot-1 forecast jump, stall episodes (C3, tip low and still within 12 mm of the pin, pin still >= 1 s),
switches at contact, per-camera track agreement.   stall_report.py RUN_DIR"""
import glob, json, os, sys
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402


def near_pt(pt, P):
    P = np.asarray(P); best = (1e9, None); inside = True
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; e = b - a
        t = np.clip((pt - a) @ e / (e @ e), 0, 1); q = a + t * e; d = np.linalg.norm(pt - q)
        if d < best[0]: best = (d, q)
        if e[0] * (pt[1] - a[1]) - e[1] * (pt[0] - a[0]) < 0: inside = False
    return (0.0 if inside else best[0]), best[1]


def gq(pt, pose):
    return min((near_pt(np.asarray(pt[:2], float), Q) for Q in DC.pin_polys(tuple(pose))), key=lambda z: z[0])


def side_gap(tip, pose, u, r):
    g, q = gq(tip, pose); n = q - np.asarray(tip[:2]); n /= max(np.linalg.norm(n), 1e-9)
    c = float(n @ u); return ("behind" if c > 0.7 else "side" if c > 0 else "front"), 1e3 * (g - r)


def push(p):
    S = json.load(open(f"{p}/summary.json")) if os.path.exists(f"{p}/summary.json") else {}
    L = [json.loads(l) for l in open(f"{p}/log.jsonl")]
    D = [json.loads(l) for l in open(f"{p}/dash.jsonl")]
    st = [d["data"] for d in D if d["type"] == "state"]
    r = float(st[0].get("pusher_r") or 0.00304)
    g = np.array((S.get("declutter") or {}).get("target", st[0]["goal"])[:2])
    b0, b1 = np.array(st[0]["box"][:3]), np.array(st[-1]["box"][:3])
    res = S.get("results") or []
    print(f"== {os.path.basename(p)}: {L[-1]['t'] - L[0]['t']:.0f} s, result {[(round(x['time'], 1), x['success'], round(1e3 * x['pos_err'])) for x in res]}"
          f" stop {S.get('stop')} abort {S.get('aborted')}")
    print(f"   pin -> goal {1e3 * np.linalg.norm(g - b0[:2]):.0f} mm, pin moved {1e3 * np.linalg.norm(b1[:2] - b0[:2]):.1f} mm, "
          f"end err {1e3 * np.linalg.norm(g - b1[:2]):.0f} mm; cycle p50 {np.median(np.diff([l['t'] for l in L])):.2f} s, "
          f"wall_ms p50 {np.median([l['wall_ms'] for l in L]):.0f}")
    print(f"   modes {dict(Counter(l['mode'] for l in L))}, switches {dict(Counter(l['reason'] for l in L if l['reason']))}")
    # C3 plans
    R = []
    for d in [d["data"] for d in D if d["type"] == "plan" and d["data"]["mode"] == "c3"]:
        o = np.array(d["obj"]); e = np.array(d["ee"]); u = g - o[0, :2]; u /= max(np.linalg.norm(u), 1e-9)
        sd, gp = side_gap(e[0], o[0], u, r)
        rp = min(gq(e[k], o[k])[0] for k in range(1, len(e))) - r
        rr = min(gq(e[k], o[0])[0] for k in range(1, len(e))) - r
        R.append((sd, gp, 1e3 * (e[-1] - e[0])[:2] @ u, rp < 0.001, rr < 0.001, 1e3 * np.linalg.norm(o[1, :2] - o[0, :2])))
    if R:
        sides = Counter(x[0] for x in R); gp = np.array([x[1] for x in R])
        print(f"   {len(R)} C3 plans: tip {', '.join(f'{k} {100 * v / len(R):.0f}%' for k, v in sides.items())}; gap p50 {np.median(gp):.1f} mm;"
              f" planned tip -> goal p50 {np.median([x[2] for x in R]):+.1f} mm; knot-1 forecast jump p50 {np.median([x[5] for x in R]):.1f} mm;"
              f" plans touching forecast {100 * np.mean([x[3] for x in R]):.0f}% / REAL pin {100 * np.mean([x[4] for x in R]):.0f}%")
    # stall episodes from the 20 Hz trajectory
    T = np.load(f"{p}/traj.npz"); t = T["t"]; dt = np.median(np.diff(t))
    ve = np.convolve(np.r_[0, np.linalg.norm(np.diff(T["ee"][:, :2], axis=0), axis=1)] / dt, np.ones(9) / 9, "same")
    vo = np.convolve(np.r_[0, np.linalg.norm(np.diff(T["obj"][:, :2], axis=0), axis=1)] / dt, np.ones(9) / 9, "same")
    info = [side_gap(T["ee"][i], (T["obj"][i, 0], T["obj"][i, 1], T["yaw"][i]), (g - T["obj"][i, :2]) / max(np.linalg.norm(g - T["obj"][i, :2]), 1e-9), r) for i in range(len(t))]
    gaps = np.array([x[1] for x in info])
    stall = (T["mode"] == 0) & (T["ee"][:, 2] < 0.015) & (ve < 0.003) & (vo < 0.002) & (gaps < 12)
    eps, i = [], 0
    while i < len(t):
        if stall[i]:
            j = i
            while j < len(t) and stall[j]: j += 1
            if (j - i) * dt >= 1.0: eps.append((i, j))
            i = j
        else: i += 1
    c3t = (T["mode"] == 0).sum() * dt
    print(f"   stalls >= 1 s (C3, tip low and still < 12 mm off, pin still): {len(eps)}, {sum(j - i for i, j in eps) * dt:.0f} s of {c3t:.0f} s C3")
    for i, j in eps:
        sl = list(range(i, j)); sd = Counter(info[k][0] for k in sl).most_common(1)[0][0]
        print(f"     t {t[i]:5.1f}-{t[j - 1]:5.1f} s: side {sd}, gap p50 {np.median(gaps[sl]):.1f} mm")
    # switches at contact
    sw = [(l["t"], l["reason"]) for l in L if l["reason"] in ("cheaper sample", "progress")]
    at_c = 0
    for tt, rs in sw:
        k = int(np.argmin(np.abs(t - tt)))
        if gaps[k] < 2: at_c += 1
    print(f"   C3 -> repos switches: {len(sw)} ({dict(Counter(x[1] for x in sw))}), {at_c} of them with the tip within 2 mm of the pin")
    PT = [json.loads(l) for l in open(f"{p}/pin_tracks.jsonl")] if os.path.exists(f"{p}/pin_tracks.jsonl") else []
    dd = [1e3 * np.linalg.norm(np.array(x["per"][0][:2]) - np.array(x["per"][1][:2])) for x in PT if len(x.get("per") or []) >= 2]
    if dd: print(f"   track cam-vs-cam p50 {np.median(dd):.1f} / p90 {np.percentile(dd, 90):.1f} mm")


if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(sys.argv[1], "push_*"))):
        if os.path.exists(f"{p}/log.jsonl") and os.path.exists(f"{p}/traj.npz"):
            try: push(p)
            except Exception as ex: print(p, "error", ex)
