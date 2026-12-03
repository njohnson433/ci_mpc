#!/usr/bin/env python3
"""(src-pa 2026-12-03) Offline check of C3+'s candidate RANKING: does the spot cost predict the real outcome?
(user decision 12-03: rank with an honest rollout; baseline 12-02 deep dive 2: Spearman(cost at landing, progress) -0.20)

For every C3 phase of the given robot runs: the logged state at the phase start (pin pose, tip, nearest scanned
neighbour, goal; the run's own --set c3.* / cp.* overrides) is re-solved (C3+ plan, ADMM as logged) and the plan scored by
  lcs     SamplingC3._rollout_cost with cp.rank_rollout = "lcs" (PA traj_eval on the fine LCS, today's ranking)
  qs      cp.rank_rollout = "qs" (de-penetrated quasi-static pusher-slider, src-88 qs_rollout.py)
  qs_x2   qs with the planned pusher displacement doubled (the executed tip advances more than the plan's 1-3 mm; src-88)
and compared with the REAL pin progress toward the goal over the phase. Reported: Spearman(cost, progress) (more
negative = better ranking), AUC of the cost for "progress >= 2 mm" (lower cost should mean progress; AUC = P(cost of a
progressing phase < cost of a stalled one)), per run and overall; and the good-spot / bad-spot split (behind cos > 0.7
and push line < 5 mm from the pin origin).

    rank_check.py RUN_DIR [...] [--workers 8]
"""
import argparse
import ast
import glob
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phantom_annotate as PA  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, quat_yaw  # noqa: E402


def phases(pd):
    D = [json.loads(l) for l in open(os.path.join(pd, "dash.jsonl"))]
    s = json.load(open(os.path.join(pd, "summary.json")))
    z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
    if len(z["t"]) < 3:
        return [], s
    st = next(x["data"] for x in D if x["type"] == "state")
    off = st["wall"] - st["t"]
    P = [x["data"] for x in D if x["type"] == "plan" and x["data"].get("obj")]
    out, ep = [], None
    for a, b in zip(P, P[1:]):
        if b["mode"] == "c3" and a["mode"] != "c3":
            ep = b
        if a["mode"] == "c3" and b["mode"] != "c3" and ep is not None:
            i1 = int(np.argmin(np.abs(z["t"] - (a["t"] - off))))
            out.append((ep, z["obj"][i1, :2].copy()))
            ep = None
    return out, s


def solve(args):
    pd, = args
    try:
        ph, s = phases(pd)
    except Exception:  # noqa: BLE001
        return []
    if not ph:
        return []
    g = np.array([float(v) for v in s["args"]["goal"][0].split(",")])
    g[2] = math.radians(g[2]) if abs(g[2]) < 360 else 0.0
    others = np.array(s.get("others") or [[9, 9, 0]], float)
    c, geo = PA.make(int(s["args"].get("admm", 3)))
    for kv in (s.get("args") or {}).get("set") or []:
        k_, v_ = kv.split("=", 1)
        try:
            v_ = ast.literal_eval(v_)
        except (ValueError, SyntaxError):
            pass
        if k_.startswith("c3.") and k_[3:] != "admm_iter":
            setattr(c.c3.o, k_[3:], v_)
        elif k_.startswith("cp.") and hasattr(c.cp, k_[3:]):
            setattr(c.cp, k_[3:], tuple(v_) if isinstance(v_, list) else v_)
    c.set_extras([geo])
    c.reset_goal(g[:2], g[2])
    rows = []
    for ep, o_end in ph:
        o = np.array(ep["obj"][0], float)
        e = np.array(ep["ee"][0], float)
        nb = others[np.argmin(np.linalg.norm(others[:, :2] - o[:2], axis=1))]
        if np.linalg.norm(nb[:2] - o[:2]) < 0.004:
            nb = np.array([9.0, 9.0, 0.0])
        x = np.zeros(NX + 13)
        x[IQ] = quat_yaw(o[2])
        x[IPO] = [o[0], o[1], geo.h]
        x[IPE] = [e[0], e[1], 0.008]
        x[NX:NX + 4] = quat_yaw(nb[2])
        x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
        xg = c._goal_state(x)
        Q, R = c._costs(x, xg)
        try:
            c.cp.rank_rollout = "lcs"
            cost, plan = c._evaluate(x, Q, R, xg)
            if not plan.get("ok"):
                continue
            lcs = float(plan["cost_roll"])
            c.cp.rank_rollout = "qs"
            qs = c._rollout_cost(x, plan, Q, xg)
            Xf = np.asarray(plan["X_full"]).copy()
            Xf[:, IPE] = Xf[0, IPE] + 2.0 * (Xf[:, IPE] - Xf[0, IPE])
            qs2 = c._rollout_cost(x, dict(plan, X_full=Xf), Q, xg)
            # canonical honest push from this spot: the tip moves 15 mm straight toward the goal over the horizon
            # (what a push from here would do by mechanics, independent of what C3 planned)
            ug_ = (g[:2] - np.array(ep["obj"][0][:2])) / max(np.linalg.norm(g[:2] - np.array(ep["obj"][0][:2])), 1e-9)
            Xc = np.asarray(plan["X_full"]).copy()
            K_ = len(Xc)
            Xc[:, IPE] = np.c_[x[IPE][:2] + np.outer(np.linspace(0, 0.015, K_), ug_), np.full(K_, x[IPE][2])]
            qsp = c._rollout_cost(x, dict(plan, X_full=Xc), Q, xg)
            # position-only COST for both rollouts (attribution: is it the qs model or the position cost?)
            Qp = np.zeros_like(Q)
            Qp[IPO, IPO] = Q[IPO, IPO]
            c.cp.rank_rollout = "lcs"
            lcs_pos = c._rollout_cost(x, plan, Qp, xg)
            c.cp.rank_rollout = "qs"
            c.cp.rank_cost = "position"
            qs_pos = c._rollout_cost(x, plan, Q, xg)
            c.cp.rank_cost = "full"
            exp_ = x - (xg if np.ndim(xg) == 1 else xg[0])
            base_pos = float((len(plan["U_full"]) + 1) * (exp_ @ Qp @ exp_))
            # position-only: predicted pin progress toward the goal of the canonical push / of C3's own plan
            from ci_mpc_planner.c3plus.qs_rollout import rollout as _qr
            Pc = _qr(x, Xc[:, IPE], c.geom, c.pp.ee_radius, c.pp.mu_ee)
            Pp = _qr(x, np.asarray(plan["X_full"])[:, IPE], c.geom, c.pp.ee_radius, c.pp.mu_ee)
            o0_ = np.array(ep["obj"][0][:2])
            pp_push = -1e3 * (np.linalg.norm(g[:2] - o0_) - np.linalg.norm(g[:2] - Pc[-1][:2]))
            pp_plan = -1e3 * (np.linalg.norm(g[:2] - o0_) - np.linalg.norm(g[:2] - Pp[-1][:2]))
        except Exception:  # noqa: BLE001
            continue
        # cost if the pin stays put (same terms, N+1 knots): the score's BENEFIT = base - cost is comparable across
        # phases (the raw cost scales with the pin's distance to the goal, which confounds a cross-phase rank test)
        Qo = Q.copy()
        Qo[0:3, 0:3] = 0
        Qo[10:13, 10:13] = 0
        Qo[13:19, 13:19] = 0
        ex = x - (xg if np.ndim(xg) == 1 else xg[0])
        base = float((len(plan["U_full"]) + 1) * (ex @ Qo @ ex))
        prog = 1e3 * (np.linalg.norm(g[:2] - o[:2]) - np.linalg.norm(g[:2] - o_end))
        ug = (g[:2] - o[:2]) / max(np.linalg.norm(g[:2] - o[:2]), 1e-9)
        d = o[:2] - e[:2]
        cos = float(d @ ug / max(np.linalg.norm(d), 1e-9))
        offl = 1e3 * abs(ug[0] * d[1] - ug[1] * d[0])
        rows.append(dict(pd=pd, lcs_pos=lcs_pos - base_pos, qs_pos=qs_pos - base_pos, lcs=lcs, qs=qs, qs_x2=qs2, qs_push=qsp, pos_push=pp_push, pos_plan=pp_plan, base=base, prog=float(prog), good=bool(cos > 0.7 and offl < 5.0)))
    return rows


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(cost, pos):
    p, n = cost[pos], cost[~pos]
    if not len(p) or not len(n):
        return float("nan")
    return float(np.mean([(x < y) + 0.5 * (x == y) for x in p for y in n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pds = [p for r in a.runs for p in sorted(glob.glob(os.path.join(r, "push_*")))
           if re.search(r"push_\d+$", p) and os.path.exists(os.path.join(p, "dash.jsonl"))
           and os.path.exists(os.path.join(p, "traj.npz"))]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(solve, [(p,) for p in pds]):
            rows += r
    prog = np.array([r["prog"] for r in rows])
    pos = prog >= 2.0
    good = np.array([r["good"] for r in rows])
    print(f"{len(rows)} C3 phases from {len(a.runs)} runs; progress >= 2 mm in {100 * pos.mean():.0f} %; good spots "
          f"{good.sum()} ({100 * np.mean(pos[good]):.0f} % progress) vs other {(~good).sum()} ({100 * np.mean(pos[~good]):.0f} %)")
    rng = np.random.default_rng(0)
    base = np.array([r["base"] for r in rows])
    day = np.array(["12-03" if any(t_ in r["pd"] for t_ in ("_10", "_11", "_12")) and "pinpush_1" in r["pd"]
                    and int(re.findall(r"pinpush_(\d{4})", r["pd"])[0]) < 1300 and r["pd"].split("pinpush_")[1][:4]
                    in ("1048", "1114", "1121", "1138", "1147", "1159", "1224", "1242") else "12-02" for r in rows])
    for k in ("lcs", "qs", "qs_x2", "qs_push", "lcs_pos", "qs_pos", "pos_plan", "pos_push"):
        cst = np.array([r[k] for r in rows]) - (base if k in ("lcs", "qs", "qs_x2", "qs_push") else 0.0)   # lower = more progress
        for dd in ("12-02", "12-03"):
            m = day == dd
            print(f"     {k} {dd} (n {m.sum()}): Spearman {spearman(cst[m], prog[m]):+.2f}, AUC good {auc(cst[m], good[m]):.2f}")
        bs = [spearman(cst[ii], prog[ii]) for ii in (rng.integers(0, len(rows), len(rows)) for _ in range(500))]
        print(f"  {k:6s}: Spearman(cost, progress) {spearman(cst, prog):+.2f} [{np.percentile(bs, 2.5):+.2f}, "
              f"{np.percentile(bs, 97.5):+.2f}]; AUC(progress >= 2 mm) {auc(cst, pos):.2f}; AUC(good spot) {auc(cst, good):.2f}")
    json.dump(rows, open("/tmp/claude-1003/-home-njohnson-franka-ros2-ws-src/ab478652-2dda-455c-b73f-234c818acd86/scratchpad/rank_check.json", "w"))


if __name__ == "__main__":
    main()
