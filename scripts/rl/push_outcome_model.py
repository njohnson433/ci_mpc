#!/usr/bin/env python3
"""Push-outcome models for the high-level declutter planner (src-f1 2026-11-26).

Targets (push_outcome_data.py rows):
  short     the push frees fewer pins than the geometric planner expected (gain < gain_plan)
  coll      another pin moved > 3 mm (n_moved > 0)
  fail      the push did not reach its goal (not success)
  time      push duration [s] (log1p regression)
Train on the training clusters (s100-151), 5-fold GroupKFold by scene there, and test on the held-out benchmark
scenes (s0-21 rows: other configs too; reported overall and per config). Baseline "len": push length + yaw only.

  push_outcome_model.py eval  --train train_rows.pkl --test test_rows.pkl
  push_outcome_model.py fit   --train train_rows.pkl --out model.pkl
"""
import argparse
import pickle

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

TARGETS = {"short": ("clf", lambda r: float(r["gain"] < r["gain_plan"])),
           "coll": ("clf", lambda r: float(r["n_moved"] > 0)),
           "fail": ("clf", lambda r: float(not r["success"])),
           "time": ("reg", lambda r: float(np.log1p(r["time"])) if np.isfinite(r["time"]) else np.nan)}
KW = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)


def load(f):
    D = pickle.load(open(f, "rb"))
    return D["rows"], D["features"]


def model(kind):
    return HistGradientBoostingClassifier(**KW) if kind == "clf" else HistGradientBoostingRegressor(**KW)


def score(kind, y, p):
    if kind == "clf":
        return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return spearmanr(y, p).statistic


def predict(m, kind, X):
    return m.predict_proba(X)[:, 1] if kind == "clf" else m.predict(X)


def evaluate(a):
    tr, feats = load(a.train)
    te, _ = load(a.test)
    Xtr, Xte = np.array([r["x"] for r in tr]), np.array([r["x"] for r in te])
    gtr = np.array([r["seed"] for r in tr])
    ilen = [feats.index("dist"), feats.index("dyaw")]
    cfg_te = np.array([r["cfg"] for r in te])
    print(f"train {len(tr)} pushes ({len(set(gtr))} scenes), test {len(te)} pushes "
          f"({len({r['seed'] for r in te})} scenes, configs {sorted(set(cfg_te))})")
    for name, (kind, fy) in TARGETS.items():
        ytr, yte = np.array([fy(r) for r in tr]), np.array([fy(r) for r in te])
        ktr, kte = np.isfinite(ytr), np.isfinite(yte)
        cv, cvl = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        for a_, b_ in GroupKFold(5).split(Xtr[ktr], ytr[ktr], gtr[ktr]):
            ia, ib = np.where(ktr)[0][a_], np.where(ktr)[0][b_]
            cv[ib] = predict(model(kind).fit(Xtr[ia], ytr[ia]), kind, Xtr[ib])
            cvl[ib] = predict(model(kind).fit(Xtr[ia][:, ilen], ytr[ia]), kind, Xtr[ib][:, ilen])
        m = model(kind).fit(Xtr[ktr], ytr[ktr])
        ml = model(kind).fit(Xtr[ktr][:, ilen], ytr[ktr])
        pte, plen = predict(m, kind, Xte), predict(ml, kind, Xte[:, ilen])
        rate = f"rate train {np.nanmean(ytr):.2f} test {np.nanmean(yte):.2f}" if kind == "clf" else \
            f"median {np.expm1(np.nanmedian(ytr)):.1f} / {np.expm1(np.nanmedian(yte)):.1f} s"
        metric = "AUC" if kind == "clf" else "Spearman"
        print(f"{name:6s} ({rate}): {metric} CV train {score(kind, ytr[ktr], cv[ktr]):.3f} (len-only "
              f"{score(kind, ytr[ktr], cvl[ktr]):.3f}) | held-out test {score(kind, yte[kte], pte[kte]):.3f} "
              f"(len-only {score(kind, yte[kte], plen[kte]):.3f})")
        per = []
        for c in sorted(set(cfg_te)):
            k = kte & (cfg_te == c)
            per.append(f"{c.replace('PDGlsRCside', 'base')}: {score(kind, yte[k], pte[k]):.2f}")
        print("        per config:", ", ".join(per))


def fit(a):
    tr, feats = load(a.train)
    X = np.array([r["x"] for r in tr])
    out = dict(features=feats, models={})
    for name, (kind, fy) in TARGETS.items():
        y = np.array([fy(r) for r in tr])
        k = np.isfinite(y)
        out["models"][name] = (kind, model(kind).fit(X[k], y[k]))
    pickle.dump(out, open(a.out, "wb"))
    print("->", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "fit"])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test")
    ap.add_argument("--out")
    a = ap.parse_args()
    dict(eval=evaluate, fit=fit)[a.cmd](a)


if __name__ == "__main__":
    main()
