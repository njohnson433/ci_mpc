"""vec_env: outcome / trajectory spread between jobs of sg_vec.py launches (slot, history and seed spread tests).

    python3 scripts/vec_env/spread.py <launch dir> [--ref-glob 'PDS1p/*slot0_o0'] [--group regex ...]

Per job: n attempts, n success, success per attempt index, clock_end (time per goal), final pos / yaw errors, targets.
Trajectory divergence vs the reference job (traj.npz, per control tick): first sim time where any pin or the pusher
differs at all / by > 1 mm. Groups (regex on the job dir name) get their own spread statistics.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np


def load(d):
    att = list(csv.DictReader(open(os.path.join(d, "attempts.csv")))) if os.path.exists(os.path.join(d, "attempts.csv")) else []
    rc = json.load(open(os.path.join(d, "run_config.json")))
    tr = np.load(os.path.join(d, "traj.npz")) if os.path.exists(os.path.join(d, "traj.npz")) else None
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan  # noqa: E731
    return dict(name=os.path.basename(d), spec=rc["spec"], att=att, traj=tr,
                n_att=len(att), n_succ=sum(r["success"] == "True" for r in att),
                targets=[int(r["target_id"]) for r in att], succ=[r["success"] == "True" for r in att],
                clock=[f(r, "clock_end") for r in att], pos=[f(r, "pos_err_final") for r in att],
                yaw=[f(r, "yaw_err_final") for r in att], t_end=rc.get("t_end"), n_plans=rc.get("n_plans"))


def divergence(a, b, tol=1e-3):
    """(first sim t any difference, first sim t > tol [m]) between two traj.npz (aligned by tick from each job start)."""
    if a is None or b is None:
        return None, None
    m = min(len(a["t"]), len(b["t"]))
    if m == 0:
        return None, None
    t0a = a["t"][0]
    dp = np.abs(a["pins"][:m, :, :3] - b["pins"][:m, :, :3]).max((1, 2))
    du = np.abs(a["pusher"][:m] - b["pusher"][:m]).max(1)
    d = np.maximum(dp, du)
    i0 = np.nonzero(d > 0)[0]
    i1 = np.nonzero(d > tol)[0]
    return (None if not len(i0) else float(a["t"][i0[0]] - t0a)), (None if not len(i1) else float(a["t"][i1[0]] - t0a))


def summary(J, ref=None):
    out = dict(n_jobs=len(J))
    ns = np.array([j["n_succ"] for j in J], float)
    na = np.array([j["n_att"] for j in J], float)
    out["n_success"] = dict(mean=float(ns.mean()), std=float(ns.std(ddof=1)) if len(J) > 1 else 0.0,
                            min=int(ns.min()), max=int(ns.max()))
    out["n_attempts"] = dict(mean=float(na.mean()), min=int(na.min()), max=int(na.max()))
    rate = ns.sum() / max(1.0, na.sum())
    out["success_rate"] = float(rate)
    ck = np.concatenate([np.array(j["clock"], float)[np.array(j["succ"], bool)] for j in J if j["n_att"]] or [np.zeros(0)])
    out["time_per_success_s"] = dict(median=float(np.median(ck)) if len(ck) else None, n=int(len(ck)))
    # first-attempt outcome (same goal in every job until the trajectories diverge)
    fa = [j for j in J if j["n_att"]]
    out["first_attempt"] = dict(success=int(sum(j["succ"][0] for j in fa)), n=len(fa),
                                clock_std=float(np.std([j["clock"][0] for j in fa], ddof=1)) if len(fa) > 1 else 0.0,
                                targets=sorted(set(j["targets"][0] for j in fa)))
    seqs = {tuple(zip(j["targets"], j["succ"])) for j in J}
    out["distinct_outcome_sequences"] = len(seqs)
    if ref is not None:
        dv = [divergence(ref["traj"], j["traj"]) for j in J if j is not ref]
        out["diverge_any_s"] = [d[0] for d in dv]
        out["diverge_1mm_s"] = [d[1] for d in dv]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("launch")
    ap.add_argument("--ref", default="", help="job dir name of the reference job (default: first)")
    ap.add_argument("--group", nargs="*", default=[], help="regex per group on job dir names")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(os.path.expanduser(a.launch), "*", "*")) if os.path.isdir(d))
    J = [load(d) for d in dirs]
    ref = next((j for j in J if j["name"] == a.ref), J[0])
    res = dict(launch=a.launch, ref=ref["name"], all=summary(J, ref))
    for g in a.group:
        G = [j for j in J if re.search(g, j["name"])]
        if G:
            gr = next((j for j in G if j["name"] == a.ref), G[0])
            res[g] = summary(G, gr)
    res["jobs"] = [dict(name=j["name"], n_att=j["n_att"], n_succ=j["n_succ"], targets=j["targets"],
                        succ=j["succ"], clock=[round(c, 2) for c in j["clock"]], pos=[round(p, 2) for p in j["pos"]],
                        n_plans=j["n_plans"], t_end=j["t_end"]) for j in J]
    print(json.dumps({k: v for k, v in res.items() if k != "jobs"}, indent=1))
    for j in res["jobs"]:
        print(f"  {j['name']}: {j['n_succ']}/{j['n_att']} targets {j['targets']} succ {''.join('1' if s else '0' for s in j['succ'])} "
              f"clock {j['clock']}")
    json.dump(res, open(os.path.join(os.path.expanduser(a.launch), "spread.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
