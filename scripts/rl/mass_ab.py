#!/usr/bin/env python3
"""mass_ab.py (2026-11-23, src-40132): copy of qd_ab.py with the nominal PLANNER mass settings (plant pin unchanged).
Closed-loop A/B of the C3+ planner model on ALL logged robot push starts (src-f1, 2026-11-21).
Each logged push (scene, pin start, believed tip start, target) runs as a full C3+ episode (sampling, switching, stop
rules) in the push_env plant (impedance + arm stiction 1.4 N + pin sliding at mu m g + neighbour resistance + tracker
noise / latency + 0.2 s solve latency + a random 5 mm tool offset), same seeds for every setting (common random numbers).
Settings: dynamic ADMM 8 (current robot stack, no force adaptation), + force adaptation (deployed, 5 N ceiling),
dynamic ADMM 3, quasi-dynamic ADMM 3, quasi-dynamic ADMM 8.
CAVEAT: the plant's pin model is quasi-static sliding (as the new planner model) -> Isaac / robot must confirm."""
import json, math, os, sys, time
import numpy as np
sys.argv = sys.argv[:1] + sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay_calib as RC, push_env as E, glob, re

SET2 = {   # MASS_AB_SET=ffplan (src-f1: Push Anything = 1 kg model + planned-force OSC feed-forward)
    "current + ff-adapt": dict(planner=dict(qd=False, admm=8), ffa=dict(kmax=5.0)),
    "22.6 g + planned-force ff 5 N": dict(planner=dict(qd=False, admm=8), ffa=None, ff_plan=5.0),
    "1 kg + planned-force ff 3 N": dict(planner=dict(qd=False, admm=8, mass=1.0), ffa=None, ff_plan=3.0),
    "1 kg + planned-force ff 5 N": dict(planner=dict(qd=False, admm=8, mass=1.0), ffa=None, ff_plan=5.0),
}
SETTINGS = {
    "current (22.6 g)": dict(planner=dict(qd=False, admm=8), ffa=None),
    "current + ff-adapt": dict(planner=dict(qd=False, admm=8), ffa=dict(kmax=5.0)),
    "planner 1 kg": dict(planner=dict(qd=False, admm=8, mass=1.0), ffa=None),
    "planner 1 kg + ff-adapt": dict(planner=dict(qd=False, admm=8, mass=1.0), ffa=dict(kmax=5.0)),
}


def main():
    global SETTINGS
    if os.environ.get("MASS_AB_SET") == "ffplan":
        SETTINGS = SET2
    pushes = []
    for rid in "1216,1257,1335,1549".split(","):
        for d in sorted([d for d in glob.glob(f"{RC.RUNS_DIR}/pinpush_{rid}/push_*") if re.search(r"push_\d+$", d)],
                        key=lambda p: int(p.rsplit("_", 1)[1])):
            P = RC.robot_push(d)
            if P: pushes.append(P)
    SEEDS = 2
    jobs, meta = [], []
    for name, S in SETTINGS.items():
        for pi, P in enumerate(pushes):
            for sd in range(SEEDS):
                ang = np.random.default_rng(1000 * pi + sd).uniform(0, 2 * math.pi)
                rand = dict(E.DEFAULT_RAND, tool_off=(0.005 * math.cos(ang), 0.005 * math.sin(ang)))
                jobs.append(dict(scene=P["scene"], theta=dict(ffa=S["ffa"], **({"ff_plan": S["ff_plan"]} if S.get("ff_plan") else {})), rand=rand, seed=sd, t_lim=30.0,
                                 start_tip=P["start_tip"], planner=S["planner"]))
                meta.append((name, pi, sd))
    print(f"qd_ab: {len(pushes)} pushes x {SEEDS} seeds x {len(SETTINGS)} settings = {len(jobs)} episodes", flush=True)
    t0 = time.time()
    res = E.run_batch(jobs, int(os.environ.get("WORKERS", "6")))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    out = [dict(setting=m[0], push=pushes[m[1]]["src"], seed=m[2], **{k: v for k, v in r.items() if k != "rec"}) for m, r in zip(meta, res)]
    os.makedirs(os.path.expanduser("~/ci_mpc_runs/rl"), exist_ok=True)
    json.dump(out, open(os.path.expanduser(f"~/ci_mpc_runs/rl/mass_ab{'_' + os.environ['MASS_AB_SET'] if os.environ.get('MASS_AB_SET') else ''}.json"), "w"), indent=1, default=float)
    print(f"{'setting':20s} {'success':>8s} {'graspable':>9s} {'neighbour stop':>14s} {'timeout':>8s} {'errors':>6s} {'t succ med':>10s} {'static':>7s} {'land mm':>8s} {'peak N':>7s} {'nb cont':>7s} {'solve ms':>8s}")
    for name in SETTINGS:
        R = [o for o in out if o["setting"] == name]
        ok = [o for o in R if o["stop"] != "error"]
        f = lambda c: sum(1 for o in ok if c(o)) / max(len(ok), 1)
        ts = [o["t"] for o in ok if o["success"]]
        print(f"{name:20s} {f(lambda o: o['success']):8.0%} {f(lambda o: o['stop'] == 'graspable'):9.0%} {f(lambda o: o['stop'] == 'neighbour'):14.0%} "
              f"{f(lambda o: o['stop'] == 'timeout'):8.0%} {len(R) - len(ok):6d} {np.median(ts) if ts else float('nan'):10.1f} "
              f"{np.median([o['near_static_share'] for o in ok if o['near_t'] > 1.0] or [float('nan')]):7.0%} {np.median([o['land_err_mm'] for o in ok]):8.1f} "
              f"{np.median([o['peak_fc'] for o in ok]):7.2f} {np.median([o['nb_contacts'] for o in ok]):7.0f} {np.median([o['solve_ms'] for o in ok if o['solve_ms']]):8.0f}")


if __name__ == "__main__":
    main()
