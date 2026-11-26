#!/usr/bin/env python3
"""Phase 0.4 of docs/PLAN_principled_2026-11-26.md: posterior over the contact / friction parameters of the push
simulator from pooled real-push statistics (simulation-based inference, sequential neural posterior estimation).

Fixed (identified separately, 0.2 / 0.3): tip model (bias, lag, integral) and perception model. Inferred (THETA):
    mu_g        pin-table friction coefficient
    f_s         arm stiction at the tip [N]
    k_c         tip-pin contact stiffness [N/m] (log)
    e           impact restitution
    mu_ee       tip-pin friction coefficient
    mu_b, sd_b  contact-phase perception bias toward the tip [m] (mean, spread) - 0.3 showed a systematic overlap
Data x: statistics pooled over the FIT pushes (held-out runs excluded, plan 0.5):
    success, neighbour-stop, landing rates, repositions / push, static share (pooled), stall-length median,
    behind share, lead toward the pin while stalled.
Simulator: `simulate(theta, pushes)` -> x. The push_env backend is wired once push_env exposes the identified tip /
perception keys (owned by the push_env session, 2026-11-26); until then `--mock` runs a cheap stand-in simulator
for the correctness check below.
CORRECTNESS CHECK (before any real use): on the mock, plant theta*, simulate x*, infer, and require theta* inside the
90 % posterior interval for >= 80 % of 20 planted values per parameter (simulation-based calibration, coarse).
    ~/venvs/sbi/bin/python sbi_calib.py --mock --check
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NAMES = ["mu_g", "f_s", "log_k_c", "e", "mu_ee", "mu_b", "sd_b"]      # mock (check) parameter set
LOW = np.array([0.2, 0.5, np.log(5e3), 0.0, 0.05, -0.001, 0.0002])
HIGH = np.array([1.2, 3.5, np.log(1e5), 1.0, 0.8, 0.004, 0.003])
# push_env inference: f_s is NOT inferred - the mock check (2026-11-26) showed mu_g and f_s only act jointly on push
# statistics (coverage 0.70 each); f_s is identified from free space instead (0.2: 2.5 N at K 2500, honest_replay_calib
# ROBOT_TIP), mu_g from contact.
R_NAMES = ["mu_g", "log_qd_k_plant", "e", "mu_ee", "mu_b", "ou_sd", "log_ou_tau", "flip_sd"]
# 2026-11-26 posterior 2: perception error is time-structured (per-push OU, two-camera flips) -> push_env perc_ou_* /
# perc_flip_* keys (push_env session); perc_bias_sd fixed at its posterior-2 minimum, along-axis bias fixed (-0.9 mm)
R_LOW = np.array([0.2, np.log(300.0), 0.0, 0.05, -0.001, 0.0003, np.log(0.5), 0.0])
R_HIGH = np.array([1.2, np.log(5000.0), 1.0, 0.8, 0.004, 0.003, np.log(10.0), 0.008])
X_KEYS = ["succ", "nb", "land", "repos", "static", "behind"]    # per push, first T_CAP s
T_CAP = 30.0
def theta_rand(th):
    """inferred parameter vector -> push_env rand keys (single place: sbi_ppc / bo_tune use it too)."""
    th = np.asarray(th, float)
    return dict(mu_g=float(th[0]), qd_k_plant=float(np.exp(th[1])), restitution=float(th[2]), mu_ee_plant=float(th[3]),
                perc_bias_mu=float(th[4]), perc_bias_sd=0.0002, perc_ou_sd=float(th[5]), perc_ou_yaw_sd=float(th[5]) / 0.07,
                perc_ou_tau=float(np.exp(th[6])), perc_flip_sd=float(th[7]), perc_flip_yaw_sd=float(th[7]) / 0.07,
                perc_bias_along=-0.0009)


_PERC = os.path.expanduser("~/ci_mpc_runs/rl/perception_model.json")
# the perception model INLINED as a dict (push_env accepts it): a workstation path broke every job on Euler (2026-11-26)
FIXED = dict(f_s=2.5, tip_bias=(0.00144, -0.00035), perc=(json.load(open(_PERC)) if os.path.exists(_PERC) else None),
             trk_rate=18.36, latency=0.0511)   # tracker timing from tracker_model.json (push_env default 10 Hz / 80 ms)
STATS = ["succ", "nb", "land", "repos", "static", "stall_med", "behind", "lead_static"]
HELD_OUT = {"pinpush_1819", "pinpush_1834_2", "pinpush_1842", "pinpush_1848"}


def real_x(data, runs_exclude=HELD_OUT, llc="impedance", push_integral="off", ff_adapt="off"):
    """pooled robot statistics of the fit pushes of one controller condition."""
    D = [json.loads(l) for l in open(data)]
    P = [p for p in D if p["run"] not in runs_exclude and p["settings"]["llc"] == llc
         and p["settings"]["push_integral"] == push_integral and p["settings"]["ff_adapt"] == ff_adapt
         and not p["settings"].get("qd_k_ee")]
    nm = lambda v: float(np.nanmedian(v)) if len(v) else float("nan")
    st = [s for p in P for s in p["stalls"]]
    x = dict(succ=np.mean([p["robot"]["succ"] for p in P]), nb=np.mean([p["robot"]["nb"] for p in P]),
             land=np.mean([p["robot"]["land"] for p in P]), repos=np.mean([p["robot"]["repos"] for p in P]),
             static=nm([p["robot"]["static"] for p in P]), stall_med=nm(st),
             behind=nm([p["robot"].get("behind", np.nan) for p in P]), lead_static=nm([p["lead_static"] for p in P]))
    return np.array([x[k] for k in STATS], float), P


def mock_simulate(theta, rng):
    """cheap stand-in with the right qualitative couplings (NOT a physics model): used only to verify the inference
    pipeline recovers planted parameters."""
    mu_g, f_s, lkc, e, mu_ee, mu_b, sd_b = theta
    press = 1.8e-3 - mu_b                             # effective press after the perception bias [m]
    need = mu_g * 0.0226 * 9.81 + 0.3 * f_s           # force to move the pin [N]
    have = press * np.exp(lkc) * 0.05
    stuck = 1.0 / (1.0 + np.exp(4.0 * (have - need)))
    x = np.array([0.9 - 0.5 * stuck - 0.2 * e, 0.1 + 0.25 * e + 0.2 * mu_ee, 0.05 + 2.0 * sd_b * 10,
                  1.0 + 3.0 * stuck + sd_b * 300, 0.4 * stuck, 0.2 + 1.5 * stuck * mu_g, 0.6 + 0.3 * (0.5 - mu_ee),
                  1e3 * (0.6 * press - 0.2 * sd_b)])
    return x + rng.normal(0, 0.02, len(x)) * np.r_[1, 1, 1, 3, 1, 1, 1, 1]


def infer(simulate, x_obs, n_rounds=3, n_per_round=1000, seed=0):
    import torch
    from sbi.inference import SNPE
    from sbi.utils import BoxUniform
    torch.manual_seed(seed)
    prior = BoxUniform(torch.tensor(LOW, dtype=torch.float32), torch.tensor(HIGH, dtype=torch.float32))
    inf, proposal = SNPE(prior=prior), prior
    xo = torch.tensor(x_obs, dtype=torch.float32)
    for r in range(n_rounds):
        th = proposal.sample((n_per_round,))
        xs = torch.tensor(np.array([simulate(t.numpy()) for t in th]), dtype=torch.float32)
        ok = torch.isfinite(xs).all(1)
        est = inf.append_simulations(th[ok], xs[ok], proposal=proposal).train(show_train_summary=False)
        posterior = inf.build_posterior(est)
        proposal = posterior.set_default_x(xo)
    return proposal


def with_run_config(P):
    """per-push planner config from that run's summary args (push_env e41411a keys): N and declutter_cost. 24 of 60 pin
    runs ran WITHOUT --declutter-cost at N 7 (push_env had always simulated DECLUTTER_CP + N 12; push_env session)."""
    import robot_replay_calib as RC
    for p in P:
        a = json.load(open(os.path.join(RC.RUNS, p["src"], "summary.json"))).get("args") or {}
        p["planner"] = dict(p["planner"], declutter_cost=a.get("declutter_cost") or "", N=int(a.get("N") or 7))
        # per-cycle solve latency (push_env rand plan_lat_samples, 2026-11-26): that push's measured solve times
        L = [json.loads(l) for l in open(os.path.join(RC.RUNS, p["src"], "log.jsonl")) if l.strip()]
        p["plan_lat_samples"] = [float(x["solve"]) for x in L if x.get("solve")]
    return P


def fit_pushes(data, exclude=HELD_OUT):
    """full replay dicts (honest_replay_calib.load) of the impedance / no integral / no ffa fit pushes."""
    import honest_replay_calib as HC
    D = [json.loads(l) for l in open(data)]
    srcs = {p["src"] for p in D if p["run"] not in exclude and p["settings"]["llc"] == "impedance"
            and p["settings"]["push_integral"] == "off" and p["settings"]["ff_adapt"] == "off" and not p["settings"].get("qd_k_ee")}
    runs = sorted({s.split("/")[0] for s in srcs})
    return with_run_config([P for P in HC.load(runs) if P["src"] in srcs])


def robot_x_capped(P, tcap=T_CAP):
    """per-push robot statistics over the first tcap s (the simulations are capped the same way)."""
    import honest_replay_calib as HC
    import robot_replay_calib as RC
    d = os.path.join(RC.RUNS, P["src"])
    z = np.load(d + "/traj.npz", allow_pickle=True)
    act = np.where(z["mode"] != -1)[0]
    t = z["t"][act[0]:]
    k = t - t[0] <= tcap
    mode = np.array(["c3" if m == 0 else "repos" if m == 1 else "hold" for m in z["mode"][act[0]:]])[k]
    sh = HC.shape_metrics(t[k], z["ee"][act[0]:, :2][k], z["obj"][act[0]:, :2][k], mode, P["scene"]["target"])
    within = P["robot"]["t"] <= tcap
    L = [json.loads(l) for l in open(d + "/log.jsonl") if l.strip()]
    t0 = L[0]["t"] if L else 0.0
    rep = sum(1 for i in range(1, len(L)) if L[i].get("mode") == "repos" and L[i - 1].get("mode") == "c3" and L[i]["t"] - t0 <= tcap)
    rep += int(bool(L) and L[0].get("mode") == "repos")
    return np.array([float(P["robot"]["succ"] and within), float(P["robot"]["nb"] and within),
                     float(P["robot"]["land"] and within), rep, sh["static"], sh["behind"]], float)


def sim_x(r, target):
    """per-push sim statistics, computed on the TRACKED pin pose the planner saw (rec[8], push_env b442b61) like the
    robot's traj.npz; older records (no rec[8]) fall back to the true pose (2026-11-26 method fix)."""
    import honest_replay_calib as HC
    if r is None or r.get("stop") == "error":
        return None
    rec = r.get("rec")
    if rec and len(rec[0]) > 8:
        first = next((i for i, q in enumerate(rec) if q[8] is not None), None)
        rec = [q[:1] + (np.asarray(q[8], float),) + q[2:] for q in rec[first:]] if first is not None else rec
    sh = HC.env_shape(rec, target)
    return np.array([float(r["success"]), float(r["stop"] == "neighbour"), float(r["stop"] == "landing"),
                     r.get("n_repos", 0), sh.get("static", np.nan), sh.get("behind", np.nan)], float)


def build_jobs(pushes, n, seed=0):
    """n single-push simulations: theta ~ prior (uniform box), scene ~ fit pushes."""
    import math
    import push_env as E
    rng = np.random.default_rng(seed)
    jobs, meta = [], []
    for k in range(n):
        P = pushes[rng.integers(len(pushes))]
        th = R_LOW + rng.random(len(R_NAMES)) * (R_HIGH - R_LOW)
        rand = dict(E.DEFAULT_RAND, **FIXED, plan_lat=P["plan_lat"], **theta_rand(th))
        if P.get("plan_lat_samples"):
            rand["plan_lat_samples"] = P["plan_lat_samples"]
        ang = rng.uniform(0, 2 * math.pi)
        rand["tool_off"] = (0.00073 * math.cos(ang), 0.00073 * math.sin(ang))
        jobs.append(dict(scene=P["scene"], theta=dict(P["theta"]), rand=rand, seed=int(k), landing=True, setpoint={},
                         t_lim=float(min(max(P["robot"]["t"], 10.0), T_CAP)), start_tip=P["start_tip"],
                         planner=dict(P["planner"]), record=True, plan_period=P["plan_period"]))
        meta.append(dict(src=P["src"], theta=th.tolist(), target=P["scene"]["target"]))
    return jobs, meta


def posterior_nle(TH, XS, x_real, n_samples=4000, seed=0):
    """neural likelihood q(x | theta) from single-push sims; posterior over theta given ALL real pushes (iid)."""
    import torch
    from sbi.inference import NLE
    from sbi.utils import BoxUniform
    torch.manual_seed(seed)
    prior = BoxUniform(torch.tensor(R_LOW, dtype=torch.float32), torch.tensor(R_HIGH, dtype=torch.float32))
    x = torch.tensor(XS, dtype=torch.float32)
    x = x + 0.01 * torch.randn_like(x)                 # dequantise the binary / count statistics
    inf = NLE(prior=prior)
    est = inf.append_simulations(torch.tensor(TH, dtype=torch.float32), x).train(show_train_summary=False)
    post = inf.build_posterior(est, mcmc_method="slice_np_vectorized")
    xo = torch.tensor(x_real, dtype=torch.float32)
    return post.sample((n_samples,), x=xo, show_progress_bars=False).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--check", action="store_true", help="planted-parameter recovery check (mock only)")
    ap.add_argument("--data", default=os.path.expanduser("~/ci_mpc_runs/rl/real_push_dataset.jsonl"))
    ap.add_argument("--n", type=int, default=1000, help="simulations per round")
    ap.add_argument("--planted", type=int, default=20)
    ap.add_argument("--build", type=int, default=0, help="write N single-push simulation jobs (push_env_dist format)")
    ap.add_argument("--work", default=os.path.expanduser("~/ci_mpc_runs/rl/sbi_contact"))
    ap.add_argument("--infer", action="store_true", help="fit the likelihood on the merged results, sample the posterior")
    a = ap.parse_args()
    if a.build:
        import push_env_dist as PD
        os.makedirs(a.work, exist_ok=True)
        P = fit_pushes(a.data)
        jobs, meta = build_jobs(P, a.build)
        PD.save_jobs(jobs, os.path.join(a.work, "jobs.pkl"))
        json.dump(meta, open(os.path.join(a.work, "meta.json"), "w"))
        xr = [robot_x_capped(p).tolist() for p in P]
        json.dump(dict(src=[p["src"] for p in P], x=xr, keys=X_KEYS), open(os.path.join(a.work, "real_x.json"), "w"))
        print(f"{len(jobs)} jobs from {len(P)} fit pushes -> {a.work}/jobs.pkl; run: push_env_dist.py run --jobs "
              f"{a.work}/jobs.pkl --shard 0 --nshards 1 --out {a.work}/out, then merge")
        return
    if a.infer:
        import pickle
        meta = json.load(open(os.path.join(a.work, "meta.json")))
        res = pickle.load(open(os.path.join(a.work, "out", "results.pkl"), "rb"))
        TH, XS = [], []
        for m_, r in zip(meta, res):
            x = sim_x(r, m_["target"])
            if x is not None and np.isfinite(x).all():
                TH.append(m_["theta"]); XS.append(x)
        R = json.load(open(os.path.join(a.work, "real_x.json")))
        xr = np.array([x for x in R["x"] if np.isfinite(x).all()])
        print(f"{len(TH)} usable sims of {len(meta)}; {len(xr)} real pushes")
        S = posterior_nle(np.array(TH), np.array(XS), xr)
        for n_, lo_, hi_, col in zip(R_NAMES, R_LOW, R_HIGH, S.T):
            print(f"  {n_:8s} median {np.median(col):.4g}  90 % [{np.percentile(col, 5):.4g}, {np.percentile(col, 95):.4g}]  (prior [{lo_:.4g}, {hi_:.4g}])")
        np.save(os.path.join(a.work, "posterior.npy"), S)
        return
    if not a.mock:
        sys.exit("use --build N, then push_env_dist run / merge, then --infer (or --mock --check)")
    rng = np.random.default_rng(0)
    sim = lambda th: mock_simulate(th, rng)
    if a.check:
        cover = np.zeros(len(NAMES))
        for k in range(a.planted):
            th_star = LOW + rng.random(len(NAMES)) * (HIGH - LOW)
            post = infer(sim, sim(th_star), n_rounds=2, n_per_round=a.n, seed=k)
            s = post.sample((2000,), show_progress_bars=False).numpy()
            lo, hi = np.percentile(s, 5, 0), np.percentile(s, 95, 0)
            cover += (th_star >= lo) & (th_star <= hi)
            print(f"planted {k + 1}/{a.planted}: inside 90 % interval: "
                  + " ".join(f"{n}={'y' if c else 'n'}" for n, c in zip(NAMES, (th_star >= lo) & (th_star <= hi))), flush=True)
        cover /= a.planted
        print("coverage of the 90 % interval per parameter (want >= 0.8):")
        print("  " + "  ".join(f"{n} {c:.2f}" for n, c in zip(NAMES, cover)))
        print("PASS" if (cover >= 0.8).all() else "FAIL (parameters below 0.8 are not identifiable from these statistics "
                                                   "or the inference is miscalibrated)")
        return
    x_obs, P = real_x(a.data)
    print(f"robot x ({len(P)} fit pushes, impedance, no integral / ffa):", dict(zip(STATS, np.round(x_obs, 3))))


if __name__ == "__main__":
    main()
