"""(2026-12-08) Artifact travel of one C3+ plan: the distance the plan moves the part WITHOUT the pusher.

Paper (docs/paper_rss/korrektur/main.tex, end of "Background" + Sec. VII Metrics / Decisions):
    artifact travel = planned part travel - part travel of the path rollout
with the path rollout = the plan's own pusher path moved through the quasi-static pushing model of qs_rollout.py (the
part moves only while the pusher pushes it; the same model as cp.rank_rollout = "qs").

How travel is measured (identical for the plan and the rollout):
  * NET displacement of the part position (planner x, y) between the first and the last knot of the horizon, as a
    length [mm]. Not the path length: a plan that moves the part out and back would count twice, and the logged knots
    are rounded to 0.1 mm, which a path length adds up over 7 segments. Not the projection on the goal direction as
    the primary number: it needs a goal and goes negative; it is returned as well (plan_g / roll_g / art_g) because
    the phantom-plan rule of plan_vs_actual.py is defined along part -> goal.
  * Position only. The yaw change of the plan and of the rollout are returned separately [deg] and enter no travel.
  * artifact = plan - roll is SIGNED: negative when the path rollout moves the part further than the plan does.
  * share = artifact / planned travel; per plan only meaningful for a plan that moves the part, so aggregates report
    sum(artifact) / sum(planned) (travel-weighted) and the median per-plan share over plans with > 2 mm planned travel.

Inputs are exactly what the runners log per replan (push_c3plus.py log.jsonl hz / ehz, robot dash.jsonl plan obj / ee):
planned part knots [[x, y, yaw], ...] and planned tip knots [[x, y], ...] (or [[x, y, z], ...]). The tip height is not
in the old logs: z_tip (the push height cp.z_push) is used for every knot unless the tip knots carry z.

Known limitation (PROGRESS 2026-12-03 "step 5"): on real pushes that did move the part the path rollout of the PLANNED
tip path says < 1 mm in 34 % (12-02) / 53 % (12-03): the plan's tip advances less than the executed tip, so the rollout
under-forecasts and the artifact travel is biased upward. scripts/metrics/artifact_travel.py --bias quantifies it.

    python -m ci_mpc_planner.c3plus.artifact_travel      (selftest: contact push -> ~0, pusher at a gap -> planned travel)
"""
import math

import numpy as np

from .lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw
from .qs_rollout import _contact, rollout

MIN_PLAN_MM = 2.0          # per-plan shares are aggregated over plans that move the part further than this
KEYS = ("plan", "roll", "art")


def make_model(kind, mass, ee_radius, mu_ee):
    """Contact model of the path rollout, built as the runners build the planner's (ObjectGeometry of the object spec)."""
    from .objects import make_object
    pp = PlannerParams(m_obj=mass, inertia=None, mu_ee=mu_ee, ee_radius=ee_radius)
    geom = ObjectGeometry(make_object(kind, mass), pp.n_ground, pp.ground_support)
    return model_from_geom(geom, ee_radius, mu_ee)


def last_set(sets, key, default=None):
    """--set KEY=VAL list of the runners: the last one wins."""
    out = default
    for s in sets or []:
        if s.startswith(key + "="):
            out = s.split("=", 1)[1]
    return out


def model_from_args(args, extra_sets=()):
    """The rollout model from a runner's argument dict (vars(args) online, summary.json "args" offline; extra_sets =
    the robot runner's planner_sets, applied first). One function for both, so online and offline numbers agree.
    Adds z_push (tip height for tip knots without z) and dt (knot spacing) to the model dict."""
    from .controller import ControllerParams
    sets = list(extra_sets or []) + list(args.get("set") or [])
    f = lambda k, d: float(last_set(sets, k, d))  # noqa: E731
    m = make_model(args.get("object", "box"), float(args.get("mass", 0.05)),
                   f("pp.ee_radius", args.get("ee_radius") or 0.0031), f("pp.mu_ee", args.get("mu_ee", 0.42)))
    m.update(z_push=f("cp.z_push", ControllerParams().z_push), dt=f("pp.dt", PlannerParams().dt))
    return m


def model_from_geom(geom, ee_radius, mu_ee):
    rb = 0.0                # bounding radius of the footprint about the body origin (early exit: no contact possible)
    for p in geom.obj.parts:
        ext = math.hypot(p.size[0], p.size[1]) if p.kind == "box" else p.size[0]
        rb = max(rb, math.hypot(p.pos[0], p.pos[1]) + ext)
    return dict(geom=geom, ee_radius=float(ee_radius), mu_ee=float(mu_ee), rb=rb)


def _seg_min_dist(P, c):
    """min distance of the polyline P (K, 2) to the point c."""
    a, b = P[:-1] - c, P[1:] - c
    d = b - a
    den = np.maximum((d * d).sum(1), 1e-18)
    s = np.clip(-(a * d).sum(1) / den, 0.0, 1.0)
    return float(np.sqrt(((a + s[:, None] * d) ** 2).sum(1)).min()) if len(P) > 1 else float(np.linalg.norm(P[0] - c))


def plan_metrics(model, hz, ehz, z_tip, goal_xy=None, sub=4):
    """One plan. hz: planned part knots (K, 3) = x, y, yaw; ehz: planned tip knots (K, 2) or (K, 3); z_tip: tip height
    for 2-column ehz. Returns dict [mm / deg]: plan, roll, art (net travel, see module doc), share (None if plan == 0),
    plan_yaw, roll_yaw, tip (net planned tip travel), gap0 (tip-part gap at the first knot; < 0 = inside),
    and with goal_xy plan_g, roll_g, art_g (projections on part -> goal). None if the plan is unusable."""
    H, E = np.asarray(hz, float), np.asarray(ehz, float)
    if H.ndim != 2 or E.ndim != 2 or len(H) < 2 or len(E) != len(H) or not (np.isfinite(H).all() and np.isfinite(E).all()):
        return None
    geom = model["geom"]
    tip = E[:, :3] if E.shape[1] >= 3 else np.c_[E[:, :2], np.full(len(E), float(z_tip))]
    x0 = np.zeros(NX)
    x0[IPO] = [H[0, 0], H[0, 1], geom.h]
    x0[IQ] = quat_yaw(H[0, 2])
    x0[IPE] = tip[0]
    pose0 = np.array([H[0, 0], H[0, 1], H[0, 2]])
    g0, _, _ = _contact(geom, tip[0], pose0, geom.h, model["ee_radius"])
    if _seg_min_dist(tip[:, :2], H[0, :2]) > model["rb"] + model["ee_radius"] + 1e-6:
        d_roll, yaw_roll = np.zeros(2), 0.0                      # the tip path never reaches the part: no motion
    else:
        P = rollout(x0, tip, geom, model["ee_radius"], model["mu_ee"], sub=sub)
        d_roll, yaw_roll = P[-1, :2] - P[0, :2], float(P[-1, 2] - P[0, 2])
    d_plan = H[-1, :2] - H[0, :2]
    plan, roll = 1e3 * float(np.linalg.norm(d_plan)), 1e3 * float(np.linalg.norm(d_roll))
    out = dict(plan=plan, roll=roll, art=plan - roll, share=(plan - roll) / plan if plan > 0 else None,
               plan_yaw=math.degrees(float(H[-1, 2] - H[0, 2])), roll_yaw=math.degrees(yaw_roll),
               tip=1e3 * float(np.linalg.norm(tip[-1, :2] - tip[0, :2])), gap0=1e3 * g0)
    if goal_xy is not None:
        u = np.asarray(goal_xy, float)[:2] - H[0, :2]
        n = float(np.linalg.norm(u))
        if n > 1e-9:
            u = u / n
            pg, rg = 1e3 * float(d_plan @ u), 1e3 * float(d_roll @ u)
            out.update(plan_g=pg, roll_g=rg, art_g=pg - rg)
    return {k: (None if v is None else round(v, 3)) for k, v in out.items()}


def aggregate(rows, min_plan_mm=MIN_PLAN_MM):
    """Per-run (or per-configuration) summary of plan_metrics rows [mm]. Shares are fractions (0.25 = 25 %)."""
    rows = [r for r in rows if r is not None]
    if not rows:
        return dict(n=0)
    A = {k: np.array([r[k] for r in rows], float) for k in KEYS}
    out = dict(n=len(rows))
    for k in KEYS:
        out[k + "_mean"] = float(A[k].mean())
        out[k + "_median"] = float(np.median(A[k]))
    for q in (10, 25, 75, 90):
        out[f"art_p{q}"] = float(np.percentile(A["art"], q))
    sp = float(A["plan"].sum())
    out["art_share"] = float(A["art"].sum() / sp) if sp > 0 else None          # travel-weighted share
    m = A["plan"] > min_plan_mm
    out["n_moving"] = int(m.sum())                                             # plans that move the part > min_plan_mm
    out["share_median"] = float(np.median(A["art"][m] / A["plan"][m])) if m.any() else None
    out["art_gt2"] = float(np.mean(A["art"] > 2.0))                            # plans with > 2 mm artifact travel
    G = [(r["plan_g"], r["art_g"]) for r in rows if r.get("art_g") is not None]
    if G:
        G = np.array(G, float)
        out["art_g_mean"] = float(G[:, 1].mean())
        out["art_g_share"] = float(G[:, 1].sum() / G[:, 0].sum()) if abs(G[:, 0].sum()) > 1e-9 else None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def _selftest():
    m = make_model("pin", 0.0226, 0.00306, 0.2)
    z, r = 0.008, 0.00306
    ok = True
    cases = []

    def line(a, b, k=8):
        return np.array([np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * i / (k - 1) for i in range(k)])

    def log(v):                # as the runners log: 4 decimals
        return np.round(np.asarray(v, float), 4).tolist()
    # 1 contact all the way: the tip starts touching the head end face (x = +16 mm) and pushes 10 mm along -x; the plan
    #   moves the part with the tip (rigid). Expect artifact ~ 0.
    t0 = [0.5 + 0.016 + r, 0.0]
    E = line(t0, [t0[0] - 0.010, 0.0])
    Hc = np.c_[0.5 + (E[:, 0] - E[0, 0]), np.zeros(8), np.zeros(8)]
    a = plan_metrics(m, log(Hc), log(E), z, goal_xy=[0.45, 0.0])
    cases.append((f"contact push 10 mm: plan {a['plan']:.2f}, roll {a['roll']:.2f}, artifact {a['art']:+.2f} mm "
                  f"(share {a['share']:+.3f}; expect ~0)", abs(a["art"]) < 0.3 and abs(a["art_g"]) < 0.3))
    # 2 the same planned part motion, the tip 20 mm behind the part and moving the same 10 mm: never touches.
    E2 = E + [0.020, 0.0]
    b = plan_metrics(m, log(Hc), log(E2), z, goal_xy=[0.45, 0.0])
    cases.append((f"tip at a 20 mm gap, part planned 10 mm: plan {b['plan']:.2f}, roll {b['roll']:.2f}, artifact "
                  f"{b['art']:+.2f} mm (share {b['share']:.3f}; expect 10, 1)", abs(b["art"] - 10) < 0.1 and b["roll"] == 0))
    # 3 tip at rest in contact, part planned 10 mm (resting pusher, the paper's F2 case): artifact = planned travel.
    c = plan_metrics(m, log(Hc), log(np.repeat(E[:1], 8, 0)), z)
    cases.append((f"tip at rest in contact: artifact {c['art']:+.2f} mm (expect 10)", abs(c["art"] - 10) < 0.1))
    # 4 tip retreats from contact while the part is planned forward: artifact = planned travel.
    d = plan_metrics(m, log(Hc), log(line(t0, [t0[0] + 0.010, 0.0])), z)
    cases.append((f"tip retreats: artifact {d['art']:+.2f} mm (expect 10)", abs(d["art"] - 10) < 0.1))
    # 5 the plan keeps the part still while the tip pushes it 10 mm: negative artifact (rollout > plan).
    e = plan_metrics(m, log(np.repeat(Hc[:1], 8, 0)), log(E), z)
    cases.append((f"plan still, tip pushes 10 mm: artifact {e['art']:+.2f} mm (expect ~ -10)", abs(e["art"] + 10) < 0.3))
    # 6 half and half: contact push 10 mm, plan 20 mm.
    Hh = Hc.copy()
    Hh[:, 0] = 0.5 + 2 * (E[:, 0] - E[0, 0])
    f = plan_metrics(m, log(Hh), log(E), z)
    cases.append((f"plan 20 mm, contact push 10 mm: artifact {f['art']:+.2f} mm, share {f['share']:.2f} (expect 10, 0.5)",
                  abs(f["art"] - 10) < 0.3 and abs(f["share"] - 0.5) < 0.02))
    # 7 the early exit equals the full rollout (tip passing 1 mm outside the bounding circle)
    E7 = line([0.5 - 0.03, m["rb"] + r + 0.001], [0.5 + 0.03, m["rb"] + r + 0.001])
    g = plan_metrics(m, log(Hc), log(E7), z)
    x0 = np.zeros(NX)
    x0[IPO], x0[IQ] = [0.5, 0.0, m["geom"].h], quat_yaw(0.0)
    P = rollout(x0, np.c_[np.round(E7, 4), np.full(8, z)], m["geom"], r, 0.2)
    cases.append(("early exit = full rollout (no contact)", g["roll"] == 0 and float(np.abs(P[-1] - P[0]).max()) == 0))
    # 8 a tip path above the part (3-column ehz, z = 30 mm) does not move it
    h = plan_metrics(m, log(Hc), log(np.c_[E, np.full(8, 0.030)]), z)
    cases.append((f"tip 30 mm above the table: roll {h['roll']:.2f} mm (expect 0)", h["roll"] == 0))
    agg = aggregate([a, b, c, d, e, f])
    cases.append((f"aggregate: mean artifact {agg['art_mean']:.2f} mm, share {agg['art_share']:.3f}, median share "
                  f"{agg['share_median']:.2f}", abs(agg["art_mean"] - 5.0) < 0.2))
    print("artifact_travel selftest (pin, tip radius 3.06 mm, logged precision 0.1 mm):")
    for name, good in cases:
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {name}")
    print("selftest", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
