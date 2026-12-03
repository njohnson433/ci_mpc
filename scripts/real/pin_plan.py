#!/usr/bin/env python3
"""Declutter PLAN for a whole run (user, 2026-11-19): numbered pins, the full push sequence planned on a trusted pin list,
executed step by step; after each push the next step is re-checked on the UPDATED list (pin_update: the pushed pin's
tracked pose) and the remaining sequence is only re-planned when that step is no longer valid. Also renders what the
planner believes (graspable / not, clearances, the planned pushes in order) - after every plan and at the end of a run.

  pin_plan.py --pins <pins.json> --out <plan.json> [--prev <plan.json> [--done]] [--img plan.png] [--zed-dir <run>/zed]
     --done: the previous plan's first step was executed (drop it before checking the next one)
  Exit 0; plan.json: ids (stable pin numbers), pins, steps [{pin (index into pins), id, target, n_left}], graspable,
  clearance_mm, replanned (why).
Pin numbers: a new list (scan) is matched to the previous plan's pins (nearest, <= 15 mm) so a pin keeps its number over
rescans; unmatched pins get new numbers.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

REGION = (0.30, 0.70, -0.30, 0.30)          # push_c3plus_real --region default


AVOID = []          # [(pin index in the current list, target xy)]: pushes that ended in a neighbour stop (--avoid)


def load_avoid(path, P):
    """--avoid file (declutter_loop.sh appends {end, target} after a neighbour-stopped push, DECLUTTER_AVOID=1): mapped
    to the current list by the pin nearest the recorded END pose (within 20 mm). pinpush_1549: pushes 1 / 3 / 4 were the
    same pin, the same push, each stopped by the neighbour guard (e2e: up to 7 repeats until the push cap)."""
    out = []
    if not path or not os.path.exists(path):
        return out
    for rec in json.load(open(path)):
        e = np.asarray(rec["end"][:2], float)
        d = [float(np.linalg.norm(np.asarray(p, float)[:2] - e)) for p in P]
        if d and min(d) < 0.02:
            out.append((int(np.argmin(d)), [float(rec["target"][0]), float(rec["target"][1])]))
    return out


# ---- realistic push outcomes (DECLUTTER_REALISTIC=1; src-f1 / user on pinpush_0853, 2026-11-24) ---------------------
# The runner stops a push at the first graspable state (declutter.push_status) and the pin drifts; 130 robot pushes
# (scripts/real/push_outcome_fit.py, 30 runs): the pin covers a median 42 % of the planned distance, |side| median 5 /
# p75 11 / p90 19 mm; end error vs the target 24 mm median, vs the first graspable point on the line 18 mm. So:
#   (1) the plan simulates each push as landing at the first graspable point on its line (land()), not at the target;
#   (2) a sequence is scored by its fragility: each step's landing perturbed (+-LAND_SIDE sideways, early stop at
#       LAND_EARLY of the way) and the later steps re-checked; W_FRAG per broken perturbation (mean) joins the cost.
REALISTIC = os.environ.get("DECLUTTER_REALISTIC", "0") == "1"
LAND_SIDE = float(os.environ.get("DECLUTTER_LAND_SIDE", "0.012"))
LAND_EARLY = float(os.environ.get("DECLUTTER_LAND_EARLY", "0.5"))
W_FRAG = float(os.environ.get("DECLUTTER_W_FRAG", "40"))


def land(Q, i, t, g, step=0.002, stop_buffer=0.002, force=False):
    """where push (pin i -> target t) is expected to END on the poses Q: blocker / loosen pushes (pin already graspable)
    run to the target; otherwise the first point on the straight line (yaw interpolated) where push_status says
    graspable (the pin + the pins it frees, margin + stop_buffer). REALISTIC off: the target (old model)."""
    t = np.asarray(t, float)
    if not (REALISTIC or force):
        return t
    p0 = np.asarray(Q[i], float)
    if DC.is_graspable(i, Q, g):
        return t
    others = [np.asarray(q, float) for j, q in enumerate(Q) if j != i]
    need = DC.freed_by(p0, t, others, g)
    L = float(np.linalg.norm(t[:2] - p0[:2]))
    n = max(1, int(L / step))
    dyaw = (t[2] - p0[2] + np.pi) % (2 * np.pi) - np.pi
    for k in range(1, n + 1):
        f = k / n
        q = np.array([p0[0] + f * (t[0] - p0[0]), p0[1] + f * (t[1] - p0[1]), p0[2] + f * dyaw])
        if DC.push_status(q, others, g, stop_buffer=stop_buffer, need=need)[0] == "graspable":
            return q
    return t


def _legs(steps):
    """same-pin sequences (step 'segments', --seq): one entry per leg, so every straight-push check runs per leg."""
    out = []
    for st in steps:
        for t in st.get("segments") or [st["target"]]:
            out.append(dict(st, target=list(t)))
    return out


def pull_same_pin_legs(P, steps, g, tool_r):
    """--seq: move a later push of a pin to right after that pin's previous push when the whole plan stays legal and ends
    with no more blocked pins (rest_valid on the reordered plan). Same pushes, same end layout, one approach less: a strict
    improvement of the search's own cost once continuing a pin is cheaper than a new approach; the beam search misses it
    because it keeps only a few sequences per step (pinpush_0931 scan 1: #0 50 mm ... 3 pushes ... #0 15 mm)."""
    steps = [dict(s_) for s_ in steps]
    final = _left_after(P, steps, g)
    changed = True
    while changed:
        changed = False
        for k in range(1, len(steps)):
            i = int(steps[k]["pin"])
            if int(steps[k - 1]["pin"]) == i:
                continue
            j = max((m for m in range(k) if int(steps[m]["pin"]) == i), default=None)
            if j is None:
                continue
            trial = steps[:j + 1] + [steps[k]] + steps[j + 1:k] + steps[k + 1:]
            if rest_valid(P, trial, g, tool_r, final)[0]:
                steps, changed = trial, True
                break
    return steps


def group_same_pin(P, steps, g):
    """--seq (user 2026-11-25): consecutive steps on the same pin become ONE step with 'segments' (its legs' targets in
    order, 'target' = the last): the runner pushes them as successive goals without a new approach."""
    out, Q = [], [np.asarray(p, float) for p in P]
    for st in steps:
        if out and int(out[-1]["pin"]) == int(st["pin"]):
            last = out[-1]
            last["segments"] = (last.get("segments") or [last["target"]]) + [st["target"]]
            last["target"], last["n_left"] = st["target"], st["n_left"]
            last["kind"] = st.get("kind", last.get("kind"))
        else:
            out.append(dict(st))
    return out


def _apply(Q, i, t, g):
    """Q with push (i -> t) applied by the outcome model (new list)."""
    Q = [np.asarray(q, float) for q in Q]
    Q[i] = land(Q, i, t, g)
    return Q


def _rest_legal(Q, rest, g, tool_r):
    """rest_valid's per-step legality on the simulated list (no final-count check); returns the first failing step or -1."""
    Q = [np.asarray(q, float) for q in Q]
    for k, st in enumerate(_legs(rest)):
        i, t = int(st["pin"]), np.asarray(st["target"], float)
        if i >= len(Q):
            return k
        gap0 = DC.min_pin_dist(i, Q)
        if DC.min_pin_dist(i, Q[:i] + [t] + Q[i + 1:]) < min(0.002, gap0 - 0.0005):
            return k
        if not DC.leg_ok(i, Q[i], t, Q, tool_r=tool_r):
            return k
        Q = _apply(Q, i, t, g)
    return -1


def fragility(P, steps, g, tool_r):
    """mean number of later steps' plans broken per step landing perturbation: each step k's expected landing is moved
    +-LAND_SIDE across the push line and stopped at LAND_EARLY of the way; the remaining steps are re-checked
    (_rest_legal). 0 = every perturbation leaves the rest legal."""
    Q = [np.asarray(q, float) for q in P]
    steps = _legs(steps)
    broken, n = 0, 0
    for k, st in enumerate(steps[:-1]):
        i, t = int(st["pin"]), np.asarray(st["target"], float)
        q = land(Q, i, t, g)
        u = q[:2] - Q[i][:2]
        Lq = float(np.linalg.norm(u))
        if Lq > 1e-6:
            u = u / Lq
            nrm = np.array([-u[1], u[0]])
            for qq in (np.r_[q[:2] + LAND_SIDE * nrm, q[2]], np.r_[q[:2] - LAND_SIDE * nrm, q[2]],
                       np.r_[Q[i][:2] + LAND_EARLY * (q[:2] - Q[i][:2]), q[2]]):
                Qp = [np.asarray(x, float) for x in Q]
                Qp[i] = qq
                broken += int(_rest_legal(Qp, steps[k + 1:], g, tool_r) >= 0)
                n += 1
        Q[i] = q
    return broken / max(n, 1) * max(len(steps) - 1, 0), broken, n


COMMIT = os.environ.get("DECLUTTER_COMMIT", "0") == "1"


def commit_kinds(P, steps, g, tool_r):
    """DECLUTTER_COMMIT=1 (2026-11-24, pinpush_0937: pins 5 and 1 were pushed again as 'blocker' steps after their first
    push stopped at the first graspable point, 48.6 / 78.7 s each, a full cycle each): a 'free' step whose LATER steps
    need the pin at its target (the rest is illegal, or ends with more blocked pins, with the pin where the runner's
    graspable stop leaves it) becomes kind 'loosen' = the runner pushes it to its target (+-loosen tol) in one go."""
    Q = [np.asarray(q, float) for q in P]
    out, n_c = [], 0
    for k, st in enumerate(steps):
        st = dict(st)
        i, t = int(st["pin"]), np.asarray(st["target"], float)
        if st.get("kind", "free") == "free" and not DC.is_graspable(i, Q, g) and k + 1 < len(steps):
            q_l = land(Q, i, t, g, force=True)
            if float(np.linalg.norm(q_l[:2] - t[:2])) > 0.004:
                Qt = [np.asarray(x, float) for x in Q]
                Qt[i] = t
                Ql = [np.asarray(x, float) for x in Q]
                Ql[i] = q_l
                rest = steps[k + 1:]
                if _rest_legal(Ql, rest, g, tool_r) >= 0 or _left_after(Ql, rest, g) > _left_after(Qt, rest, g):
                    st["kind"], n_c = "loosen", n_c + 1
                    st["committed"] = True
        out.append(st)
        Q = [np.asarray(x, float) for x in Q]
        Q[i] = t if st.get("kind") == "loosen" else land(Q, i, t, g)
    return out, n_c


def plan_next(P, g, region, tool_r, near_miss, w_sep, r_cap, select="score", keep_free=False):
    """the real runner's choice (push_c3plus_real auto): near misses last, then plan_push."""
    inreg = [i for i, p in enumerate(P) if region[0] <= p[0] <= region[1] and region[2] <= p[1] <= region[3]]
    clr = [DC.grasp_clearance(i, P, g)[0] for i in range(len(P))]
    blocked = [i for i in inreg if clr[i] < g.margin - near_miss]
    mov = [i for i in inreg if clr[i] >= g.margin or i in blocked] if blocked else inreg
    kw = dict(reach=((region[0], region[1]), (region[2], region[3])), tool_r=tool_r, select=select, keep_free=keep_free,
              w_sep=w_sep, r_cap=r_cap, avoid=AVOID)
    pl = DC.plan_push(P, g, movable=mov, **kw)
    if pl is None and blocked and mov != inreg:
        pl = DC.plan_push(P, g, movable=inreg, **kw)
    return pl


def step_valid(P, st, g, tool_r):
    """is a planned step still worth doing and doable on the current list?"""
    i, t = st["pin"], np.asarray(st["target"], float)
    if i >= len(P):
        return False, "pin missing"
    others = [q for j, q in enumerate(P) if j != i]
    if DC.is_graspable(i, P, g) and not DC.freed_by(P[i], t, others, g):
        return False, "pin already graspable and frees nothing"
    new = P[:i] + [t] + P[i + 1:]
    if DC.min_pin_dist(i, new) < g.margin:
        return False, "target overlaps"
    if not DC.is_graspable(i, new, g):
        return False, "not graspable at target"
    if not DC.access_ok(P[i], t, P, i, tool_r=tool_r):
        return False, "no tool access"
    if not DC.path_clear(i, P[i], t, P):
        return False, "path blocked"
    if not DC.close_start_ok(i, P[i], t, P):
        return False, "close start (the guard would stop it at once)"
    return True, ""


def rest_valid(P, rest, g, tool_r, final_left):
    """search plans (2026-11-19): intermediate steps need not free a pin, so the check is: every remaining step still
    legal on the simulated list (target no closer than 2 mm to a pin unless it already was, tool access, path clear)
    and the plan still ends with no more blocked pins than it was planned for."""
    Q = [np.asarray(p, float) for p in P]
    for k, st in enumerate(_legs(rest)):
        i, t = st["pin"], np.asarray(st["target"], float)
        if i >= len(Q):
            return False, "pin missing"
        gap0 = DC.min_pin_dist(i, Q)
        new = Q[:i] + [t] + Q[i + 1:]
        if DC.min_pin_dist(i, new) < min(0.002, gap0 - 0.0005):
            return False, f"step {k + 1} (pin #{st['id']}): target overlaps"
        if DC.is_pivot(Q[i], t):
            if not DC.leg_ok(i, Q[i], t, Q, tool_r=tool_r):
                return False, f"step {k + 1} (pin #{st['id']}): pivot not free"
        else:
            if not DC.access_ok(Q[i], t, Q, i, tool_r=tool_r):
                return False, f"step {k + 1} (pin #{st['id']}): no tool access"
            if not DC.path_clear(i, Q[i], t, Q):
                return False, f"step {k + 1} (pin #{st['id']}): path blocked"
            if not DC.close_start_ok(i, Q[i], t, Q):
                return False, f"step {k + 1} (pin #{st['id']}): close start"
        Q = _apply(Q, i, t, g) if REALISTIC else new
    left = len(Q) - sum(DC.graspable(Q, g))
    if left > final_left:
        return False, f"the rest now ends with {left} blocked pins (planned {final_left})"
    return True, ""


def step_kind(P, st, g):
    """'free': the step makes its pin graspable or frees another (the push stops once that holds); 'loosen': it only
    opens gaps (the push runs to its target, --loosen-tol)."""
    i, t = st["pin"], np.asarray(st["target"], float)
    new = P[:i] + [t] + P[i + 1:]
    if DC.is_graspable(i, new, g) or DC.freed_by(P[i], t, [q for j, q in enumerate(P) if j != i], g):
        return "free"
    return "loosen"


def _left_after(P, steps, g):
    Q = [np.asarray(p, float) for p in P]
    for st in _legs(steps):
        Q = _apply(Q, int(st["pin"]), st["target"], g)
    return len(Q) - sum(DC.graspable(Q, g))


def merge_same_pin(P, steps, g, tool_r):
    """Consecutive steps on the SAME pin -> one straight push to the last target, if that push is legal on the poses at
    that point of the plan (rest_valid's per-step checks: target clearance, tool access, path clear, reach). The search's
    discrete pushes (16 directions x 4 radii x +-30 deg) chain two pushes of one pin to reach a spot off that grid (user,
    pinpush_1549 plan: #6, #6 and #0 ... #0 with nearby targets); each extra robot push costs a look / start / descent
    (~15-25 s) and another chance to break the plan. The final layout is unchanged, so final_left stays the same."""
    Q = [np.asarray(p, float) for p in P]
    out = []
    k = 0
    while k < len(steps):
        st = dict(steps[k])
        i = int(st["pin"])
        j = k + 1
        while j < len(steps) and int(steps[j]["pin"]) == i:
            t = np.asarray(steps[j]["target"], float)
            gap0 = DC.min_pin_dist(i, Q)
            new = Q[:i] + [t] + Q[i + 1:]
            # DECLUTTER_MERGE_MAX [m] (2026-11-24, user on pinpush_0937 scan_1: two pushes of pin 8 merged into one
            # 129 mm push across the board, legal only with every earlier step landing as planned; plan_push itself
            # never plans more than 10 cm): longer merges are not made (the two legs stay). REALISTIC: 0.10 by default.
            mmax = float(os.environ.get("DECLUTTER_MERGE_MAX", "0.10" if REALISTIC else "0"))
            if (DC.min_pin_dist(i, new) >= min(0.002, gap0 - 0.0005) and DC.access_ok(Q[i], t, Q, i, tool_r=tool_r)
                    and DC.path_clear(i, Q[i], t, Q) and DC.reach_ok(Q[i], t)
                    and (mmax <= 0 or float(np.linalg.norm(t[:2] - Q[i][:2])) <= mmax)):
                st = dict(steps[j])                  # one push straight to the later target
                j += 1
                continue
            # the straight push is not legal (it passes a neighbour, pinpush_1549 #6): drop the CORRECTION push if
            # the plan still ends with no more blocked pins and its remaining steps stay legal with the pin at the
            # earlier target (the second leg was 1.5 cm there)
            rest_ = [dict(x) for x in steps[j + 1:]]
            Qd = [np.asarray(q, float) for q in Q]
            Qd[i] = np.asarray(st["target"], float)
            ok_rest = rest_valid(Qd, rest_, g, tool_r, _left_after(P, steps, g))[0] if rest_ else (
                len(Qd) - sum(DC.graspable(Qd, g)) <= _left_after(P, steps, g))
            if ok_rest:
                j += 1                               # drop steps[j], keep st (the first target)
                continue
            break
        st["kind"] = step_kind(Q, st, g)
        out.append(st)
        Q = _apply(Q, i, st["target"], g)
        k = j
    return out


def _greedy_rest(Q, g, a, n):
    """greedy completion (plan_next per step) of the poses Q: [(pin, target, n_left)]."""
    Q, out = [np.array(p) for p in Q], []
    for _ in range(n):
        pl = plan_next(Q, g, REGION, a.tool_r, a.near_miss, a.w_sep, a.sep_cap)
        if pl is None:
            break
        out.append((int(pl.pin), np.asarray(pl.target, float), int(pl.n_left)))
        Q = _apply(Q, int(pl.pin), pl.target, g)
    return out


def plan_lookahead(P, ids, g, a, max_steps=12, k_max=None):
    """DECLUTTER_LOOKAHEAD=1 (2026-11-23, user on pinpush_1658 at 458 s): the greedy step picks the push that frees
    the most pins NOW (100 per blocked pin vs 10 per cm), so a 7 cm push of an inner pin (#9) beat a 3 cm push of the
    outer pin just pushed (#1), although the whole plan starting with #1 costs less (413 vs 427, same 4 pushes, all
    free). Here every pin's best single push (same rules / validity as plan_next) is a candidate first step, the rest is
    completed greedily, and the full sequence with the lowest declutter.sequence_cost wins (k_max best-scored
    candidates). Only the first step changes vs greedy; the robot replans after every push anyway."""
    inreg = [i for i, p in enumerate(P) if REGION[0] <= p[0] <= REGION[1] and REGION[2] <= p[1] <= REGION[3]]
    clr = [DC.grasp_clearance(i, P, g)[0] for i in range(len(P))]
    blocked = [i for i in inreg if clr[i] < g.margin - a.near_miss]
    mov = [i for i in inreg if clr[i] >= g.margin or i in blocked] if blocked else inreg
    kw = dict(reach=((REGION[0], REGION[1]), (REGION[2], REGION[3])), tool_r=a.tool_r, w_sep=a.w_sep, r_cap=a.sep_cap,
              avoid=AVOID)
    cands = [pu for pu in (DC.plan_push(P, g, movable=[i], **kw) for i in mov) if pu is not None]
    if not cands and blocked and mov != inreg:
        cands = [pu for pu in (DC.plan_push(P, g, movable=[i], **kw) for i in inreg) if pu is not None]
    if not cands:
        return [], all(DC.graspable(P, g))
    k_max = k_max or int(os.environ.get("DECLUTTER_LOOKAHEAD_K", "5"))   # each candidate = one greedy completion (~3-4 s)
    cands = sorted(cands, key=lambda pu: pu.score)[:k_max]
    nw = min(len(cands), int(os.environ.get("DECLUTTER_PLAN_WORKERS", "5")))
    if nw > 1:
        # each candidate's greedy completion is independent (~2-12 s each): forked workers (globals AVOID / REALISTIC
        # inherited), 0853 scan: 75 s -> ~1/nw
        import multiprocessing as mp
        with mp.get_context("fork").Pool(nw) as pool:
            res = pool.starmap(_cand_cost, [(P, pu, g, a, max_steps) for pu in cands])
    else:
        res = [_cand_cost(P, pu, g, a, max_steps) for pu in cands]
    best = min(res, key=lambda r_: r_[0])
    greedy_first = cands[0].pin
    print(f"pin_plan: lookahead over {len(cands)} first pushes: #{ids[best[1][0][0]]} (sequence cost {best[0]:.0f}"
          f"{'' if best[1][0][0] == greedy_first else f'; greedy would start with #{ids[greedy_first]}'})", flush=True)
    Q, steps = [np.array(p) for p in P], []
    for i, t, nl in best[1]:
        steps.append(dict(pin=i, id=int(ids[i]), target=[float(v) for v in t], n_left=nl, kind="free"))
        Q = _apply(Q, i, t, g)
    return steps, all(DC.graspable(Q, g))


def _cand_cost(P, pu, g, a, max_steps):
    """one lookahead candidate: first push pu, greedy completion; (cost, seq)."""
    best = None
    for pu in [pu]:
        Q = _apply(P, int(pu.pin), pu.target, g)
        seq = [(int(pu.pin), np.asarray(pu.target, float), int(pu.n_left))] + _greedy_rest(Q, g, a, max_steps - 1)
        cost = DC.sequence_cost(P, [(i, t) for i, t, _ in seq], g, w_sep=a.search_w_sep)
        if REALISTIC:
            # the cost of the poses the pushes are expected to REACH (sequence_cost places pins on their targets) and
            # the fragility of the order
            Qe = [np.asarray(q, float) for q in P]
            for i_, t_, _ in seq:
                Qe = _apply(Qe, i_, t_, g)
            left_e = len(Qe) - sum(DC.graspable(Qe, g))
            left_t = _left_target(P, seq, g)
            fr, _, _ = fragility(P, [dict(pin=i_, target=t_) for i_, t_, _ in seq], g, a.tool_r)
            cost += DC.W_LEFT * max(0, left_e - left_t) + W_FRAG * fr
        if best is None or cost < best[0]:
            best = (cost, seq)
    return best


def _left_target(P, seq, g):
    Q = [np.asarray(q, float) for q in P]
    for i, t, _ in seq:
        Q[i] = np.asarray(t, float)
    return len(Q) - sum(DC.graspable(Q, g))


def plan_sequence(P, ids, g, a, max_steps=12):
    if a.planner == "best":
        # greedy first; only if it leaves pins blocked also plan_search, and the cheaper plan by the same total cost
        # (declutter.sequence_cost) wins. Benchmark 2026-11-19 (20 random + 14 real clusters): greedy 32/34 sorted,
        # 8 pins left; search alone 29-33/34; best 33/34, 4 pins left, 112 vs 111 pushes (pinpush_1321: greedy 2
        # pushes / 4 left, search 4 pushes / 0 left)
        a.planner = "greedy"
        sg, fg = plan_sequence(P, ids, g, a, max_steps)
        if fg:
            # greedy frees every pin (search never had a cheaper plan there, 34 clusters) -> keep greedy (also keeps an
            # order rule such as outside-in)
            a.planner, a.chosen = "best", "greedy"
            return sg, fg
        # greedy leaves pins blocked. Before 12-03 an order rule (DECLUTTER_SELECT=centroid) kept greedy anyway, so
        # pinpush_1402 stopped at 6 / 8 with the touching centre pair "no valid push"; plan_search solves that list with
        # 3 pushes of 15-30 mm, 0 left -> fall through to search (the cheaper complete plan wins, as below)
        a.planner = "search"
        ss, fs = plan_sequence(P, ids, g, a, max_steps)
        a.planner = "best"
        cg = DC.sequence_cost(P, [(s_["pin"], s_["target"]) for s_ in sg], g, w_sep=a.search_w_sep)
        cs = DC.sequence_cost(P, [(s_["pin"], s_["target"]) for s_ in ss], g, w_sep=a.search_w_sep)
        if REALISTIC:       # same realism terms for both: expected leftovers beyond the target model, fragility
            for nm_, st_l in (("g", sg), ("s", ss)):
                seq_ = [(s_["pin"], s_["target"], 0) for s_ in st_l]
                extra = DC.W_LEFT * max(0, _left_after(P, st_l, g) - _left_target(P, seq_, g)) + \
                    W_FRAG * fragility(P, st_l, g, a.tool_r)[0]
                if nm_ == "g":
                    cg += extra
                else:
                    cs += extra
        a.chosen = "search" if cs < cg else "greedy"
        print(f"pin_plan: greedy {len(sg)} pushes cost {cg:.0f}, search {len(ss)} pushes cost {cs:.0f} -> {a.chosen}",
              flush=True)
        return (ss, fs) if cs < cg else (sg, fg)
    if a.planner == "search":
        kw_s = dict(avoid=AVOID) if (AVOID and "avoid" in DC.plan_search.__code__.co_varnames) else {}
        if a.search_rot:
            kw_s["rot_opts"] = tuple(sg_ * math.radians(float(v_)) for v_ in a.search_rot.split(",") for sg_ in (1, -1))
        if a.search_yaw:
            kw_s["yaw_opts"] = tuple(sorted({sg_ * math.radians(float(v_)) for v_ in a.search_yaw.split(",") for sg_ in (1, -1)}))
        if a.search_c_cont >= 0:
            kw_s["c_cont"] = a.search_c_cont
        if a.search_c_turn >= 0:
            kw_s["c_turn"] = a.search_c_turn
        st_, cost, info = DC.plan_search(P, g, reach=((REGION[0], REGION[1]), (REGION[2], REGION[3])), tool_r=a.tool_r,
                                        w_sep=a.search_w_sep, depth=a.search_depth, time_budget=a.search_budget, **kw_s)
        Q, steps = [np.array(p) for p in P], []
        for s_ in st_:
            d = dict(pin=int(s_.pin), id=int(ids[s_.pin]), target=[float(v) for v in s_.target], n_left=int(s_.n_left))
            d["kind"] = step_kind(Q, d, g)
            steps.append(d)
            Q = _apply(Q, int(s_.pin), s_.target, g)
        return steps, all(DC.graspable(Q, g))
    # DECLUTTER_SELECT=centroid (user 2026-11-23, pinpush_1749: pins were pushed inside -> out; wants outside -> in, the
    # original design "furthest-first"): every step = the outermost not-yet-graspable pin with a valid push
    # (declutter.plan_push select="centroid"); takes precedence over DECLUTTER_LOOKAHEAD. hybrid = score + centroid terms.
    sel = os.environ.get("DECLUTTER_SELECT", "score")
    if (os.environ.get("DECLUTTER_LOOKAHEAD", "0") == "1" or REALISTIC) and sel == "score":
        return plan_lookahead(P, ids, g, a, max_steps)
    Q, steps = [np.array(p) for p in P], []
    for _ in range(max_steps):
        pl = plan_next(Q, g, REGION, a.tool_r, a.near_miss, a.w_sep, a.sep_cap, select=sel)
        if pl is None:
            break
        steps.append(dict(pin=int(pl.pin), id=int(ids[pl.pin]), target=[float(v) for v in pl.target], n_left=int(pl.n_left),
                          kind="free"))
        Q = _apply(Q, int(pl.pin), pl.target, g)
    return steps, all(DC.graspable(Q, g))


def match_ids(P, prev):
    """stable numbers: nearest previous pin within 15 mm (greedy, closest pairs first)."""
    if not prev:
        return list(range(len(P)))
    PP = [np.asarray(p) for p in prev["pins"]]
    pairs = sorted((np.linalg.norm(P[i][:2] - PP[j][:2]), i, j) for i in range(len(P)) for j in range(len(PP)))
    ids, used = [None] * len(P), set()
    for d, i, j in pairs:
        if d > 0.015:
            break
        if ids[i] is None and j not in used:
            ids[i], used = prev["ids"][j], used | {j}
    nxt = max(prev["ids"] + [-1]) + 1
    for i in range(len(P)):
        if ids[i] is None:
            ids[i], nxt = nxt, nxt + 1
    return ids


def render(P, ids, steps, g, path, title="", zed_dir=None, table_z=0.0033):
    """top-down: pins (grey), best grasp's finger pads (thick) + margin outline (thin), green = graspable, red = not;
    planned pushes as arrows to the target outline, numbered in order. With zed_dir: the newest ZED still beside it."""
    sc, W, H = 3500, 820, 820
    c = np.mean([p[:2] for p in P], 0)
    img = np.full((H, W, 3), 255, np.uint8)

    def px(xy):                                  # robot view from the front: +x up, +y left
        return int(W / 2 - (xy[1] - c[1]) * sc), int(H / 2 - (xy[0] - c[0]) * sc + 40)
    for st in steps:                                       # planned targets first (under everything)
        for poly in DC.pin_polys(st["target"]):
            cv2.polylines(img, [np.array([px(v) for v in poly], np.int32)], True, (200, 140, 40), 1, cv2.LINE_AA)
    for i, p in enumerate(P):
        clr, (part, sl) = DC.grasp_clearance(i, P, g)
        ok = clr >= g.margin
        col = (40, 150, 40) if ok else (40, 40, 220)
        for poly in DC.pin_polys(p):
            cv2.fillPoly(img, [np.array([px(v) for v in poly], np.int32)], (110, 110, 110))
        for f in DC.finger_polys(p, part, sl, g):
            cv2.polylines(img, [np.array([px(v) for v in f], np.int32)], True, col, 2, cv2.LINE_AA)
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.array([px(v) for v in f], np.int32)], 1)
            k = int(2 * g.margin * sc) + 1
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 1, cv2.LINE_AA)
        u, v = px(p[:2])
        cv2.putText(img, f"#{ids[i]}", (u - 14, v + 5), 0, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"{1e3 * clr:.1f}" if np.isfinite(clr) else "free", (u + 14, v - 12), 0, 0.5, col, 2)
    for k, st in enumerate(steps):
        pts_ = [P[st["pin"]][:2]] + [np.asarray(t_)[:2] for t_ in (st.get("segments") or [st["target"]])]
        for q0_, q1_ in zip(pts_[:-2], pts_[1:-1]):       # earlier legs of a same-pin sequence: plain segments
            cv2.line(img, px(q0_), px(q1_), (200, 120, 0), 2, cv2.LINE_AA)
            cv2.circle(img, px(q1_), 4, (200, 120, 0), -1)
        a_, b_ = px(pts_[-2]), px(pts_[-1])
        cv2.arrowedLine(img, a_, b_, (200, 120, 0), 2, cv2.LINE_AA, tipLength=0.15)
        cv2.circle(img, b_, 13, (200, 120, 0), -1)
        cv2.putText(img, str(k + 1), (b_[0] - 6, b_[1] + 6), 0, 0.55, (255, 255, 255), 2)
    n_ok = sum(DC.graspable(P, g))
    cv2.putText(img, title, (10, 24), 0, 0.6, (0, 0, 0), 2)
    cv2.putText(img, f"{n_ok}/{len(P)} graspable (green), {len(steps)} planned pushes (blue, in order)", (10, 50), 0, 0.55,
                (0, 0, 0), 1)
    cv2.putText(img, f"small number = grasp clearance [mm], need >= {1e3 * g.margin:.0f}", (10, 72), 0, 0.45,
                (60, 60, 60), 1)
    cv2.putText(img, "thick = finger pads (best head grasp), thin = pads + margin; front view (+x up)",
                (10, 92), 0, 0.45, (60, 60, 60), 1)
    L = int(0.02 * sc)
    cv2.line(img, (20, H - 25), (20 + L, H - 25), (0, 0, 0), 2)
    cv2.putText(img, "2 cm", (20, H - 32), 0, 0.5, (0, 0, 0), 1)
    if zed_dir and os.path.isdir(zed_dir):
        try:
            import pin_detect_zed as PD
            f = sorted(x for x in os.listdir(zed_dir) if x.startswith("zed_") and x.endswith(".png"))[-1]
            z = cv2.imread(os.path.join(zed_dir, f))
            cam = PD.Cam(os.path.join(zed_dir, "zed_calib.json"))
            for i, p in enumerate(P):
                ok = DC.grasp_clearance(i, P, g)[0] >= g.margin
                for part in (PD.HEAD, PD.SHANK):
                    uv = cam.project(PD.box_corners(p, part, table_z))
                    cv2.polylines(z, [cv2.convexHull(np.round(uv).astype(np.int32))], True,
                                  (40, 200, 40) if ok else (40, 40, 230), 1)
                uv = cam.project(np.array([[p[0], p[1], table_z + 0.01]]))[0]
                cv2.putText(z, f"#{ids[i]}", (int(uv[0]) + 5, int(uv[1]) - 5), 0, 0.45, (0, 0, 255), 1)
            uv = cam.project(np.array([[p[0], p[1], table_z] for p in P]))
            x0, y0 = np.maximum(uv.min(0).astype(int) - 60, 0)
            x1, y1 = uv.max(0).astype(int) + 60
            crop = z[y0:y1, x0:x1]
            crop = cv2.resize(crop, None, fx=H / crop.shape[0], fy=H / crop.shape[0], interpolation=cv2.INTER_CUBIC)
            cv2.putText(crop, f"ZED {f} (check only, 0.7 px/mm)", (10, 24), 0, 0.6, (0, 0, 255), 2)
            img = np.hstack([img, crop])
        except Exception as e:                                 # noqa: BLE001 (the image must never stop the run)
            print(f"pin_plan: ZED overlay skipped ({e})", flush=True)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pins", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev", default="")
    ap.add_argument("--done", action="store_true")
    ap.add_argument("--img", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--zed-dir", default="")
    ap.add_argument("--ref-pins", default="", help="pin list (pin_update pins_after.json, same order as --prev's pins) "
                    "that numbers a NEW list (scan) instead of --prev's pins: the pushed pin's tracked end pose keeps its "
                    "number over a rescan (pinpush_1241: pin #4 moved > 15 mm and came back as #7)")
    ap.add_argument("--render-only", action="store_true", help="only the image of --pins (+ --prev ids), no planning")
    ap.add_argument("--grasp-margin", type=float, default=0.012)
    ap.add_argument("--near-miss", type=float, default=0.0015)
    ap.add_argument("--w-sep", type=float, default=1.0)
    ap.add_argument("--sep-cap", type=float, default=0.03)
    ap.add_argument("--tool-r", type=float, default=0.0031)
    ap.add_argument("--avoid", default="", help="avoid file (declutter_loop.sh, DECLUTTER_AVOID=1): pushes that ended in a "
                    "neighbour stop; the planner does not plan the same pin / target (15 mm) again")
    ap.add_argument("--planner", choices=["best", "search", "greedy"], default="best", help="best (default) = "
                    "greedy, + plan_search when greedy leaves pins blocked (cheaper total cost wins), both with the "
                    "inner-pin cost (declutter.W_IN) and W_LEFT 1000 (e2e 2026-11-20: 89/89 vs 85/89 without the inner "
                    "cost); search = declutter.plan_search alone; greedy = one-move rule (plan_push). (outin removed "
                    "2026-11-20: 85/89 vs 89/89)")
    ap.add_argument("--search-w-sep", type=float, default=0.1)
    ap.add_argument("--search-c-cont", type=float, default=-1.0, help="plan_search: cost of continuing the previous "
                    "step's pin in about the same direction (no new approach); < 0 = c_push (old behaviour)")
    ap.add_argument("--search-c-turn", type=float, default=-1.0, help="plan_search: cost of continuing the previous "
                    "step's pin in another direction (local repositioning); < 0 = c_push")
    ap.add_argument("--search-rot", default="", help="plan_search pivots about the head, degrees, e.g. '30,60,90' "
                    "(both signs); '' = none (old behaviour)")
    ap.add_argument("--search-yaw", default="", help="plan_search yaw changes WITH a translation, degrees, e.g. '0' "
                    "(the robot pushes position-only, so planned yaw changes are not executed); '' = 0,+-30 (old)")
    ap.add_argument("--seq", action="store_true", help="consecutive pushes of one pin = one step with 'segments' "
                    "(the runner pushes them in one go); replaces the straight same-pin merge")
    ap.add_argument("--search-depth", type=int, default=8)
    ap.add_argument("--search-budget", type=float, default=90.0, help="[s] planning time limit")
    a = ap.parse_args()
    pj = json.load(open(a.pins))
    P = [np.asarray(p["pose"], float) for p in pj["pins"]]
    prev = json.load(open(a.prev)) if a.prev and os.path.exists(a.prev) else None
    g = DC.Gripper(margin=a.grasp_margin)
    AVOID[:] = load_avoid(a.avoid, P)
    if AVOID:
        print(f"pin_plan: avoiding {len(AVOID)} neighbour-stopped push(es)", flush=True)
    if prev and pj.get("from_pins") and os.path.abspath(pj["from_pins"]) == os.path.abspath(prev.get("source", "")) \
            and len(prev["ids"]) == len(P):
        ids = list(prev["ids"])          # tracked list (pin_update): same pins, same order -> same numbers
    else:
        ref = prev
        if prev and a.ref_pins and os.path.exists(a.ref_pins):
            rp = json.load(open(a.ref_pins))
            if len(rp.get("pins", [])) == len(prev["ids"]):
                ref = dict(prev, pins=[q["pose"] for q in rp["pins"]])
        ids = match_ids(P, ref)
    if a.render_only:
        render(P, ids, [], g, a.img or a.out, a.title, a.zed_dir)
        return 0
    t0 = time.time()
    steps, why = None, "new list"
    if prev and prev.get("steps"):
        rest = prev["steps"][1:] if a.done else prev["steps"]
        if rest:
            # map the remaining steps onto the current list by pin number
            idx = {pid: i for i, pid in enumerate(ids)}
            rest = [dict(s, pin=idx[s["id"]]) for s in rest if s["id"] in idx]
            if not rest:
                ok, why_ = False, "no steps left"
            else:
                # every plan: the next step must still be worth doing (greedy plans) and the WHOLE rest must still be
                # legal and end no worse than planned (declutter_e2e batch1: kept greedy plans ended with 2-4 pins
                # blocked)
                ok, why_ = (step_valid(P, rest[0], g, a.tool_r) if prev.get("chosen", prev.get("planner")) == "greedy"
                            else (True, ""))
                if ok:
                    ok, why_ = rest_valid(P, rest, g, a.tool_r, prev.get("final_left", 0))
                if ok and any(j == rest[0]["pin"] and np.linalg.norm(np.asarray(rest[0]["target"][:2]) - np.asarray(txy)) <
                              0.015 for j, txy in AVOID):
                    ok, why_ = False, "it repeats a neighbour-stopped push"
            if ok:
                steps, why = rest, f"kept the plan ({len(rest)} steps left)"
            else:
                why = f"next step (pin #{prev['steps'][1 if a.done else 0]['id']}) invalid: {why_} -> replanned"
        else:
            why = "plan finished -> check / replan"
    if steps is None:
        steps, fin = plan_sequence(P, ids, g, a)
        if a.seq and len(steps) > 1:
            n0 = len(steps)
            steps = group_same_pin(P, pull_same_pin_legs(P, steps, g, a.tool_r), g)
            if len(steps) < n0:
                print(f"pin_plan: {n0} pushes -> {len(steps)} steps (same-pin sequences: " + ", ".join(
                    f"#{s_['id']} x{len(s_['segments'])}" for s_ in steps if s_.get("segments")) + ")", flush=True)
        elif os.environ.get("DECLUTTER_MERGE", "1") == "1" and len(steps) > 1:
            n0 = len(steps)
            steps = merge_same_pin(P, steps, g, a.tool_r)
            if len(steps) < n0:
                print(f"pin_plan: merged {n0 - len(steps)} same-pin push(es) ({n0} -> {len(steps)} pushes)", flush=True)
        if COMMIT and steps:
            steps, n_c = commit_kinds(P, steps, g, a.tool_r)
            if n_c:
                print(f"pin_plan: {n_c} step(s) committed to their target (later steps need the pin there): " +
                      ", ".join(f"#{s_['id']}" for s_ in steps if s_.get("committed")), flush=True)
    gr = DC.graspable(P, g)
    final_left = _left_after(P, steps, g) if steps else len(P) - sum(gr)
    out = dict(pins=[p.tolist() for p in P], ids=ids, steps=steps, graspable=gr, planner=a.planner, final_left=final_left,
               chosen=getattr(a, "chosen", a.planner),
               clearance_mm=[float(1e3 * DC.grasp_clearance(i, P, g)[0]) for i in range(len(P))], replanned=why,
               source=a.pins, plan_s=time.time() - t0, realistic=REALISTIC)
    if REALISTIC and steps:
        fr, nb_, nn_ = fragility(P, steps, g, a.tool_r)
        out["fragility"] = dict(score=fr, broken=nb_, n=nn_)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"pin_plan: {sum(gr)}/{len(P)} graspable; {why}; {len(steps)} pushes planned: " +
          ", ".join(f"#{s['id']}{'' if s.get('kind', 'free') == 'free' else '(loosen)'}" for s in steps) +
          f" -> {final_left} blocked at the end ({time.time() - t0:.1f} s) -> {a.out}", flush=True)
    if a.img:
        render(P, ids, steps, g, a.img, a.title or os.path.basename(os.path.dirname(a.out)), a.zed_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
