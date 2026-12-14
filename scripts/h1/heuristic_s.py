"""Heuristic LCS scale s actually used by the part-scale arm (pH) in the H1 test stage, per replan (2026-12-14).

C3+ with c3.scale_fixed = 0 scales the LCS at every solve by s = ||A||_F / ||D||_F of the LCS it builds at the
planning state (c3plus.py / c3plus_hpipm.py, scale_lcs). s is not logged, so it is recomputed here:
for every C3 replan (cycles.csv plan_mode "c3") of every test-stage pH run, rebuild the planner's input exactly as
s1_planner.C3Planner.plan does (planner_state -> clutter_update -> multi_state -> ctrl.fac.build) from
  - traj.npz: all body poses and the pusher at the replan's sim time (cycles.csv sim_t_plan),
  - goals.csv: the clutter snapshot time of the attempt (episode clutter_snapshot: poses at goal set),
  - the episode's observation noise, reproduced draw by draw (np.random.default_rng(episode seed + 1000), 2 position
    + 1 yaw normal per plan request, in cycles.csv order),
and take s = ||A|| / ||D||. Velocities are set to 0 (s does not depend on them: checked on logged calls).
--validate DIR...: compare against the exact s of runs with logged planner calls (diag_requests.pkl; coarse pass):
the s of each logged request, and that s is the one C3Plus.solve uses for the current-state solve (solver patched).

Output: docs/results/h1_test/HEURISTIC_S.md, heuristic_s.json, figs/fig_h1_heuristic_s.(pdf|png).

    ~/venvs/mjc3/bin/python scripts/h1/heuristic_s.py [--procs 4] [--validate RUN_DIR ...]
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.expanduser("~/wt_vecenv/ci_mpc_planner"))
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{REPO}/docs/results/h1_test"
COARSE = f"{REPO}/docs/results/h1_coarse"
H1 = os.path.expanduser("~/ci_mpc_runs/vec_env/h1")
RUNS = f"{H1}/h1t/runs"
MANIFEST = os.path.expanduser("~/ci_mpc_runs/vec_env/h1t_manifest.json")
CACHE = os.path.expanduser("~/ci_mpc_runs/vec_env/h1/s_heur/s_per_replan.npz")   # per-replan s (unit, run, s)
GRID = (0.005, 0.015, 0.043, 0.13, 0.4, 1.49, 4.47)          # coarse-pass fixed-s grid (h1_coarse.S_COARSE)


def make_planner(cfg, kinds, masses):
    from ci_mpc_planner import s1_planner as SP
    cfg = json.loads(json.dumps(cfg))
    cfg["over"]["cp"]["eval_workers"] = 0          # no process pool: only fac.build is used
    return SP.C3Planner(cfg, kinds=kinds, masses=masses)


def s_of_state(P, target, pusher, pos, quat_wxyz, obs_pos, obs_quat, clutter):
    """s = ||A|| / ||D|| of the LCS C3Planner.plan builds for this request. pos / quat_wxyz: all bodies (world);
    clutter: [(j, pos, quat_wxyz)] snapshot. Mirrors s1_planner.planner_state (velocities 0)."""
    from ci_mpc_planner import s1_episode as SE
    from ci_mpc_planner.c3plus.lcs import NX
    x = np.zeros(NX)
    x[0:3] = pusher
    x[3:7] = obs_quat
    x[7:10] = np.asarray(obs_pos, float) - [0.0, 0.0, P.table_z]
    cl = [dict(kind=P.kinds[j], pos=np.asarray(p, float).tolist(), quat_wxyz=np.asarray(q, float).tolist(),
               lin_vel=[0.0] * 3, ang_vel=[0.0] * 3, mass=P.masses[j]) for j, p, q in clutter]
    if cl and (P.aware or P.route_on):
        P.clutter_update(x, [(k["kind"], k["pos"][0], k["pos"][1], SE.planar_yaw(k["quat_wxyz"])) for k in cl])
    if cl and P.multi > 0:
        x = P.multi_state(x, cl)
    L = P.ctrl.fac.build(x)
    return float(np.linalg.norm(L.A) / np.linalg.norm(L.D))


def run_s(d):
    """[(attempt_id, cycle, sim_t, plan_mode, s or None)] for every plan request of run dir d (s for c3 plans)."""
    from ci_mpc_planner import s1_episode as SE
    rc = json.load(open(f"{d}/run_config.json"))
    ep = rc["episode"]
    P = make_planner(rc["planner_cfg"], rc["kinds"], rc["masses"])
    z = np.load(f"{d}/traj.npz")
    t, B, Pu = z["t"], z["pins"], z["pusher"]
    q_wxyz = B[:, :, [6, 3, 4, 5]]                   # traj quaternions are x y z w
    G = {int(g["attempt_idx"]): float(g["t"]) for g in csv.DictReader(open(f"{d}/goals.csv"))}
    rng = np.random.default_rng(int(ep["seed"]) + 1000)
    nb = B.shape[1]
    tgt = {r["attempt_id"]: int(r["target_id"]) for r in csv.DictReader(open(f"{d}/attempts.csv"))}

    def idx(tt):
        i = int(np.searchsorted(t, tt - 1e-6))
        i = min(max(i, 0), len(t) - 1)
        if i > 0 and abs(t[i - 1] - tt) < abs(t[i] - tt):
            i -= 1
        return i, abs(t[i] - tt)

    out, worst = [], 0.0
    for r in csv.DictReader(open(f"{d}/cycles.csv")):
        if not r["sim_t_plan"] or r["sim_t_plan"] == "nan":
            continue
        a = r["attempt_id"]
        k = tgt[a]
        i, e = idx(float(r["sim_t_plan"]))
        worst = max(worst, e)
        pos = B[i, k, :3].copy()
        q = q_wxyz[i, k].copy()
        if ep["obs_pos_std"] > 0:
            pos[:2] += rng.normal(0.0, ep["obs_pos_std"], 2)
        if ep["obs_yaw_std"] > 0:
            q = SE.quat_mul(SE.quat_yaw(float(rng.normal(0.0, ep["obs_yaw_std"]))), q)
        s = None
        if r["plan_mode"] == "c3":
            j, _ = idx(G[int(a.split("_a")[-1])])
            clutter = [(m, B[j, m, :3], q_wxyz[j, m]) for m in range(nb) if m != k]
            s = s_of_state(P, k, Pu[i], B[i, :, :3], q_wxyz[i], pos, q, clutter)
        out.append((a, int(r["cycle"]), float(r["sim_t_plan"]), r["plan_mode"], s))
    return out, worst


def validate(dirs):
    """exact s (logged requests) vs run_s reconstruction, and exact s == the solver's current-state s."""
    import pickle
    from ci_mpc_planner.c3plus import c3plus as C
    from ci_mpc_planner import s1_planner as SP
    from ci_mpc_planner import s1_episode as SE
    rec = []
    orig = C.C3Plus.solve

    def wrap(self, lcs, *a, **k):
        rec.append(float(np.linalg.norm(lcs.A) / np.linalg.norm(lcs.D)))
        return orig(self, lcs, *a, **k)
    C.C3Plus.solve = wrap
    rep = []
    for d in dirs:
        D = pickle.load(open(f"{d}/diag_requests.pkl", "rb"))
        P = make_planner(D["planner_cfg"], D["kinds"], D["masses"])
        exact = {}
        n_solver = ok_solver = 0
        for c in D["cycles"]:
            if c["plan"].mode != "c3":
                continue
            r = c["req"]
            P.restore(c["state"])
            st = r.state
            s = s_of_state(P, r.target, st.pusher, st.pos, st.quat, r.obs_pos, r.obs_quat,
                           [(j, p, q) for j, p, q, _, _ in r.clutter])
            exact[(r.attempt_id, r.cycle)] = s
            if n_solver < 15:                     # the solver itself uses this s (full plan call, slow)
                P.restore(c["state"])
                rec.clear()
                P.plan(r)
                n_solver += 1
                ok_solver += bool(rec) and abs(rec[0] / s - 1) < 1e-9
        mine, worst = run_s(d)
        m = {(a, cy): s for a, cy, _, mode, s in mine if s is not None}
        common = sorted(set(m) & set(exact))
        rel = np.array([abs(m[k] / exact[k] - 1) for k in common])
        rep.append(dict(run=d, exact_c3=len(exact), recon_c3=len(m), matched=len(common),
                        max_rel=float(rel.max()) if len(rel) else None, t_grid_err=worst,
                        solver_check=f"{ok_solver}/{n_solver}"))
        print(rep[-1], flush=True)
    C.C3Plus.solve = orig
    return rep


def job(k):
    cfg, seed = k
    try:
        r, w = run_s(f"{RUNS}/{cfg}/s{seed}")
        return k, [x[4] for x in r if x[4] is not None], sum(x[3] == "c3" for x in r), len(r), w, None
    except Exception as e:  # noqa: BLE001
        return k, [], 0, 0, 0.0, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--validate", nargs="*", default=None)
    ap.add_argument("--plot-only", action="store_true", help="tables + figure from the cache (no recompute)")
    a = ap.parse_args()
    if a.validate is not None:
        dirs = a.validate or default_validation_dirs()
        rep = validate(dirs)
        json.dump(rep, open(f"{OUT}/heuristic_s_validation.json", "w"), indent=1)
        return
    M = json.load(open(MANIFEST))
    unit_of = {(u["object"], u["mass_g"], v): lab for lab, u in M["units"].items() for v in u["variants"]}
    jobs, meta = [], {}
    for r in M["runs"]:
        if r["variant"] != "pH":
            continue
        k = (r["config"], r["seed"])
        if k not in meta and os.path.exists(f"{RUNS}/{r['config']}/s{r['seed']}/cycles.csv"):
            meta[k] = unit_of[(r["object"], r["mass_g"], r["variant"])]
            jobs.append(k)
    S = defaultdict(list)
    per_run = defaultdict(list)
    n_all = defaultdict(int)
    errs, worst = [], 0.0
    if a.plot_only:
        z = np.load(CACHE, allow_pickle=True)
        for u, rk, sv in zip(z["unit"], z["run"], z["s"]):
            S[str(u)].append(float(sv))
        for u, rk, na in zip(z["run_unit"], z["run_key"], z["run_plans"]):
            n_all[str(u)] += int(na)
        for u in set(z["unit"]):
            m = z["unit"] == u
            per_run[str(u)] = [float(np.median(z["s"][m & (z["run"] == r)])) for r in set(z["run"][m])]
        worst = float(z["worst"])
    else:
        cu, cr, cs, ru, rk_, rp = [], [], [], [], [], []
        with Pool(a.procs) as pool:
            for k, s, nc, na, w, err in pool.imap_unordered(job, jobs, chunksize=2):
                u = meta[k]
                if err:
                    errs.append((k, err))
                    continue
                S[u] += s
                if s:
                    per_run[u].append(float(np.median(s)))
                n_all[u] += na
                worst = max(worst, w)
                key = f"{k[0]}/s{k[1]}"
                cu += [u] * len(s); cr += [key] * len(s); cs += s
                ru.append(u); rk_.append(key); rp.append(na)
        np.savez_compressed(CACHE, unit=np.array(cu), run=np.array(cr), s=np.array(cs), run_unit=np.array(ru),
                            run_key=np.array(rk_), run_plans=np.array(rp), worst=worst)
    if errs:
        print("ERRORS:", errs[:5], len(errs))
    sel = json.load(open(f"{COARSE}/selection_final.json"))["per_unit"]
    succ = {(r["unit"], r["variant"]): r for r in csv.DictReader(open(f"{COARSE}/success_by_variant.csv"))}
    units = {}
    for u in M["units"]:
        v = np.array(S[u])
        if not len(v):
            continue
        med = float(np.median(v))
        near = min(GRID, key=lambda g: abs(math.log(g / med)))
        tag = "s" + f"{near:g}".replace(".", "")
        cs = succ.get((u, tag))
        units[u] = dict(
            mass_kg=M["units"][u].get("mass_g"), runs=len(per_run[u]), plans=n_all[u], c3_replans=int(len(v)),
            median=med, q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), min=float(v.min()),
            max=float(v.max()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
            run_median_range=(float(min(per_run[u])), float(max(per_run[u]))),
            nearest_grid=near, nearest_grid_factor=float(max(near / med, med / near)),
            coarse_success_nearest=float(cs["success"]) if cs else None,
            coarse_success_nearest_ci=(float(cs["ci_lo"]), float(cs["ci_hi"])) if cs else None,
            coarse_success_pH=float(succ[(u, "pH")]["success"]),
            best_fixed_s=sel[u]["best_s"], tied=sel[u]["tied"],
            coarse_success_best=float(succ[(u, "s" + f"{sel[u]['best_s']:g}".replace(".", ""))]["success"]))
    json.dump(dict(units=units, traj_time_match_max_s=worst, errors=errs), open(f"{OUT}/heuristic_s.json", "w"),
              indent=1)
    write_md(units, worst)
    figure(units, S)
    print(f"written {OUT}/HEURISTIC_S.md; max |traj t - sim_t_plan| {worst:.2e} s")


def default_validation_dirs():
    import glob
    out = []
    for pat in ("h1c1/runs/PDS2H1_pH/s0", "h1c2n/runs/OS_decH1pHr0_nut_m8/s0", "h1c2/runs/OS_decH1pHr0_pa_T/s0",
                "h1c2w/runs/OS_decH1pHr0_ycb_wrench/s0", "h1c2/runs/OS_decH1pHr0_cube_wood__m5/s0",
                "h1c2/runs/OS_decH1pHr0_cube_wood__m1000/s0"):
        out += [d for d in glob.glob(f"{H1}/{pat}") if os.path.exists(f"{d}/diag_requests.pkl")]
    return out


# hand-written reading of the table (2026-12-14); re-check it if the data change
RESULT = """## Result

- **The heuristic is effectively a constant per part, proportional to mass.** Within a unit, s varies little: the IQR
  is within -3.5 / +1.4 % of the median, and the range is a factor of 1.3-2.3 (contact configuration). For the wood cube,
  s / mass = 0.134-0.135 per kg at every mass from 5 g to 1 kg, so part scale = a fixed s of about 0.135 x m [kg].
- **Pin: median 8.8e-4 (IQR 8.5e-4 - 8.9e-4), not 0.0064.** 0.0064 is the heuristic's value for a different part: the
  22.6 g T in the released Push Anything implementation. Same formula, different A and D: D maps contact impulses to
  velocities (dt M^-1 J^T), so it grows as mass and rotational inertia shrink. Per kg of model mass, s is 0.039 for
  the slender pin (22.6 g), 0.033 for the nut (6 g), 0.12 for the wrench (252 g), 0.135 for the cube, 0.26 for our T
  (50 g: 0.0132) and 0.28 for Push Anything's T. The same T shape gives nearly the same s in both LCSs; the pin's s is
  7x smaller than the T's at equal mass because of its geometry.
- **Part scale is 1.9-670x below s = 0.13 for 9 of 10 units** (pin 150x, nut 670x, cube 5 g 190x, 22.6 g 43x, 50 g
  19x, T 10x, wrench 4.3x, cube 200 g 4.8x, 500 g 1.9x). Only the 1 kg cube's heuristic (0.134) sits at 0.13, and
  there part scale and s = 0.13 perform the same (coarse 79.5 vs 74.2 %; test first goal +0.7 pp, Holm p 1.0).
- **Coarse success rises from the heuristic's s towards 0.13.** For the pin, nut and 5 g cube the heuristic lies
  below the grid (5.7-26x under its lowest value 0.005). There, coarse success goes from part scale (9.8 / 16.1 /
  25.7 %) through s = 0.005 (15.7 / 24.8 / 52.4 %) up to the best s (61-93 %). The H1 effect of "part scale vs 0.13" is
  therefore an effect of a much smaller s on the light parts.

"""


def fs(x):
    return f"{x:.3g}" if x >= 1e-3 else f"{x:.2e}"


def write_md(units, worst):
    V = json.load(open(f"{OUT}/heuristic_s_validation.json")) if os.path.exists(f"{OUT}/heuristic_s_validation.json") \
        else []
    L = ["# Heuristic s actually used by the part-scale arm (H1 test stage)", "",
         "Generated by `scripts/h1/heuristic_s.py`. With `c3.scale_fixed = 0` (part scale, pH) C3+ scales the LCS at "
         "every solve by **s = ||A||_F / ||D||_F** of the LCS it builds at the planning state. s is not logged; it is "
         "recomputed for every C3 replan of every test-stage pH run from the logged poses (traj.npz at the replan's "
         "sim time, the clutter snapshot at goal set, the episode's observation noise reproduced draw by draw) with "
         "the planner's own LCS code. Repositioning plans (no C3 plan executed) are left out.", "",
         "**Validation** against runs with logged planner calls (coarse pass, exact requests): "]
    if V:
        tot = sum(x["matched"] for x in V)
        mx = max(x["max_rel"] for x in V if x["max_rel"] is not None)
        sc = [x["solver_check"] for x in V]
        L[-1] += (f"{tot} C3 replans in {len(V)} runs (pin, nut, T, wrench, cube 5 g / 1 kg); reconstructed s equals "
                  f"the exact s within a relative {mx:.1e}; the solver's own s for the current-state solve equals it "
                  f"in {', '.join(sc)} replayed calls. Time match traj vs replan time: max {worst:.1e} s.")
    L += ["", RESULT.rstrip("\n"), "", "## s per unit (per C3 replan)", "",
          "| unit | runs | C3 replans | **median s** | IQR | range (min - max) | p5 - p95 | coarse grid value nearest "
          "to the median | coarse success there | coarse success pH | best fixed s (coarse) | coarse success there |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plot_h1_test as PT
    for u in [u for u in PT.ORDER if u in units]:
        x = units[u]
        cn = x["coarse_success_nearest"]
        ci = x["coarse_success_nearest_ci"]
        L.append(f"| {u} | {x['runs']} | {x['c3_replans']} | **{fs(x['median'])}** | {fs(x['q25'])} - {fs(x['q75'])} | "
                 f"{fs(x['min'])} - {fs(x['max'])} | {fs(x['p5'])} - {fs(x['p95'])} | {x['nearest_grid']:g} "
                 f"({x['nearest_grid_factor']:.1f}x off) | "
                 f"{'-' if cn is None else f'{100 * cn:.1f} % [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]'} | "
                 f"{100 * x['coarse_success_pH']:.1f} % | {x['best_fixed_s']:g} | {100 * x['coarse_success_best']:.1f} % |")
    L += ["", "Coarse success = goal success (5 mm / 0.1 rad within 90 s) of the coarse pass on the tuning scenes, with its "
          "95 % run-bootstrap CI (`../h1_coarse/success_by_variant.csv`); stop-and-go coupling, so not comparable in "
          "absolute terms with the test stage. Nearest = nearest in log s. The grid starts at 0.005: where the median "
          "is far below it, \"nearest\" is only the grid's lowest value, not a run at the heuristic's s.", ""]
    open(f"{OUT}/HEURISTIC_S.md", "w").write("\n".join(L) + "\n")


def figure(units, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import plot_h1_test as PT
    PT.style()
    U = [u for u in PT.ORDER if u in units]
    fig, ax = plt.subplots(figsize=(7.16, 2.8))
    data = [np.array(S[u]) for u in U]
    for g in GRID:                                   # the coarse-pass fixed-s grid, labelled at the right edge
        ax.axhline(g, color="#d9d9d9", lw=0.6, zorder=0)
        ax.annotate(f"{g:g}", (1.0, g), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=PT.INK2)
    ax.annotate("(coarse-pass\ngrid of s)", (1.0, 0.005), xycoords=("axes fraction", "data"), xytext=(3, -9),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=PT.INK2)
    ax.axhline(0.13, color=PT.COL["G"], lw=1.0, ls="--", zorder=1)
    ax.boxplot(data, positions=range(len(U)), widths=0.42, whis=(5, 95), showfliers=False, patch_artist=True,
               medianprops=dict(color=PT.INK, lw=0.8), whiskerprops=dict(color=PT.COL["pH"], lw=1.0),
               capprops=dict(color=PT.COL["pH"], lw=1.0), boxprops=dict(facecolor=PT.COL["pH"], lw=0))
    for i, u in enumerate(U):
        x = units[u]
        ax.plot([i, i], [x["min"], x["max"]], color=PT.COL["pH"], lw=0.7, ls=":", zorder=1)
        ax.plot(i, x["median"], PT.MRK["pH"], ms=5, mfc=PT.COL["pH"], mec=PT.INK, mew=0.6, zorder=4)
        ax.annotate(f"{x['median']:.2g}", (i, x["min"]), xytext=(0, -3), textcoords="offset points", ha="center",
                    va="top", fontsize=8, color=PT.INK)
        ax.plot(i + 0.3, x["best_fixed_s"], PT.MRK["O"], ms=5.5, mfc=PT.COL["O"], mec=PT.INK, mew=0.6, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(2e-5, 8)
    ax.set_xticks(range(len(U)))
    ax.set_xticklabels([PT.XLAB.get(u, u) for u in U])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("LCS scale s")
    ax.set_xlim(-0.6, len(U) - 0.4)
    h = [plt.Line2D([], [], marker=PT.MRK["pH"], ls="none", mfc=PT.COL["pH"], mec=PT.INK, mew=0.6, ms=5,
                    label="part scale: heuristic s per C3 replan (test stage)"),
         plt.Line2D([], [], marker=PT.MRK["O"], ls="none", mfc=PT.COL["O"], mec=PT.INK, mew=0.6, ms=5.5,
                    label="best fixed s (coarse pass)"),
         plt.Line2D([], [], color=PT.COL["G"], ls="--", lw=1.0, label="s = 0.13")]
    ax.legend(handles=h, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.4,
              columnspacing=1.2, borderaxespad=0.2)
    PT.save(fig, f"{OUT}/figs", "fig_h1_heuristic_s")


if __name__ == "__main__":
    main()
