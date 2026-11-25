#!/usr/bin/env python3
"""Phase 4 groundwork (docs/PLAN_principled_2026-11-26.md): probabilistic push-outcome model from logged real pushes.

p(outcome | push geometry, controller) for the declutter sequence planner's missing risk term (pinpush_1848 at 376.6 s:
one 70 mm push of a pinched pin through the cluster beat two short pushes of its neighbours - the cost had no risk).
Features (scene at push start, declutter geometry): push length; pushed pin's gap to the nearest pin at the start, the
minimum along the straight push path (pin swept start -> target, yaw interpolated) and at the target; number of pins
whose centre is within 50 mm of the path; controller condition (impedance / +ffa / +integral / jointpos) as covariates.
Labels: neighbour stop, success (graspable / at goal), long push (> 15 s).
Evaluation: GroupKFold by RUN (no run in both train and test): ROC AUC and Brier score vs the base rate; L2 logistic
regression (interpretable) vs gradient boosting (non-linear check).
    ~/venvs/sbi/bin/python push_outcome_model.py      (needs sklearn: the sbi venv has it)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

DATA = os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl")
FEAT = ["length_mm", "gap_start_mm", "gap_path_mm", "gap_target_mm", "n_near_path", "ffa", "integral", "jointpos"]


def geometry(scene):
    P = [np.asarray(q, float) for q in scene["pins"]]
    i = scene["pin"]
    a, t = P[i], np.asarray(scene["target"], float)
    L = float(np.linalg.norm(t[:2] - a[:2]))
    dyaw = (t[2] - a[2] + math.pi) % (2 * math.pi) - math.pi
    gaps = []
    for s in np.linspace(0, 1, 15):
        Q = list(P)
        Q[i] = np.r_[a[:2] + s * (t[:2] - a[:2]), a[2] + s * dyaw]
        gaps.append(DC.min_pin_dist(i, Q))
    seg = t[:2] - a[:2]
    near = 0
    for j, q in enumerate(P):
        if j == i:
            continue
        u = np.clip(np.dot(q[:2] - a[:2], seg) / max(np.dot(seg, seg), 1e-12), 0, 1)
        near += np.linalg.norm(q[:2] - (a[:2] + u * seg)) < 0.05
    cap = lambda g: min(float(g), 0.1) * 1e3          # inf (no neighbour) -> 100 mm
    return [L * 1e3, cap(gaps[0]), cap(min(gaps)), cap(gaps[-1]), near]


def main():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    D = [json.loads(l) for l in open(DATA)]
    X, Y, G = [], {"neighbour": [], "success": [], "long": []}, []
    for p in D:
        s = p["settings"]
        X.append(geometry(p["scene"]) + [float(s["ff_adapt"] == "on"), float(s["push_integral"] == "on"),
                                         float(s["llc"] == "joint_position")])
        Y["neighbour"].append(int(p["robot"]["nb"]))
        Y["success"].append(int(p["robot"]["succ"]))
        Y["long"].append(int(p["robot"]["t"] > 15.0))
        G.append(p["run"])
    X, G = np.array(X), np.array(G)
    print(f"{len(X)} pushes, {len(set(G))} runs; feature medians: "
          + ", ".join(f"{n} {v:.1f}" for n, v in zip(FEAT, np.median(X, 0))))
    out = {}
    for lab, y in Y.items():
        y = np.array(y)
        base = y.mean()
        res = {}
        for name, mk in (("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))),
                         ("boosting", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05))):
            pr = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=5).split(X, y, G):
                m = mk().fit(X[tr], y[tr])
                pr[te] = m.predict_proba(X[te])[:, 1]
            res[name] = dict(auc=roc_auc_score(y, pr), brier=brier_score_loss(y, pr))
        bb = brier_score_loss(y, np.full(len(y), base))
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)
        coef = dict(zip(FEAT, lr[-1].coef_[0]))
        out[lab] = dict(base=base, brier_base=bb, **{k: v for k, v in res.items()}, coef_std=coef)
        print(f"\n{lab}: base rate {base:.2f}, Brier of the base rate {bb:.3f}")
        for name, r in res.items():
            print(f"  {name:9s} grouped-CV AUC {r['auc']:.2f}  Brier {r['brier']:.3f} ({100 * (1 - r['brier'] / bb):+.0f} % vs base)")
        print("  logistic coefficients (per 1 sd, + = more likely): "
              + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(coef.items(), key=lambda kv: -abs(kv[1]))))
    json.dump(out, open(os.path.expanduser("~/ci_mpc_runs/rl/push_outcome_model.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
