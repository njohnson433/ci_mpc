"""Side-by-side: our plans (per-mass scale, fixed scale; robot states) vs Push Anything (their solver, logged Push-T
solves at 1 kg and at pin mass). Everything along the goal direction, medians over plans."""
import numpy as np, sys
O, E = sys.argv[1], sys.argv[2]
def ours(f):
    z = np.load(f, allow_pickle=True); mg, dt = float(z["mumg"]), float(z["dt"])
    R = []
    for ser, ag in zip(z["ser"], z["act_g"]):
        a = np.array([np.asarray(r, float) for r in ser]); N = len(a)
        R.append(dict(T=N * dt, vee0=1e3 * a[0, 24], fe0=a[0, 21] / mg, fg0=a[0, 22] / mg, feh=a[:, 21].mean() / mg,
                      fgh=a[:, 22].mean() / mg, plan=1e3 * dt * a[:, 4].sum(), tip=1e3 * dt * a[:, 24].sum(),
                      exact=1e3 * dt * a[:, 5].sum(), act=1e3 * ag))
    return R
def theirs(f):
    return [dict(T=r["g_T"], vee0=r["g_vee0"], fe0=r["g_fe0"], fg0=r["g_fg0"], feh=r["g_feh"], fgh=r["g_fgh"],
                 plan=r["g_plan"], tip=r["g_tip"], exact=r["g_exact"], act=r["g_act"]) for r in np.load(f, allow_pickle=True)]
cols = [("Ours, per-mass scale (robot plans)", ours(f"{O}/cmp_on.npz")), ("Ours, fixed 0.043 (same states)", ours(f"{O}/cmp_fix.npz")),
        ("Push Anything, 1 kg (their logs)", theirs(f"{E}/replay_rows_cmp1kg.npy")), ("Push Anything at pin mass", theirs(f"{E}/replay_rows_cmppin.npy"))]
g = lambda R, k: np.array([r[k] for r in R], float)
def share(R):
    e, t = g(R, "fe0"), g(R, "fg0"); ok = (e + t) > 1e-4
    return np.median(t[ok] / (e + t)[ok])
lines = [("plans", lambda R: f"{len(R)}"), ("horizon [s]", lambda R: f"{np.median(g(R,'T')):.2f}"),
         ("planned tip velocity, first knot [mm/s]", lambda R: f"{np.median(g(R,'vee0')):+.1f}"),
         ("pusher force, first knot [mu m g]", lambda R: f"{np.median(g(R,'fe0')):+.3f}"),
         ("table force, first knot [mu m g]", lambda R: f"{np.median(g(R,'fg0')):+.3f}"),
         ("table share of forward force, first knot", lambda R: f"{share(R):.0%}"),
         ("table force, horizon mean [mu m g]", lambda R: f"{np.median(g(R,'fgh')):+.3f}"),
         ("plans where the table propels (horizon mean > 0)", lambda R: f"{np.mean(g(R,'fgh') > 0):.0%}"),
         ("planned tip travel [mm/s]", lambda R: f"{np.median(g(R,'tip')/g(R,'T')):+.1f}"),
         ("planned object travel [mm/s]", lambda R: f"{np.median(g(R,'plan')/g(R,'T')):+.1f}"),
         ("exact physics, plan's inputs [mm/s]", lambda R: f"{np.median(g(R,'exact')/g(R,'T')):+.2f}"),
         ("exact / planned (summed)", lambda R: f"{g(R,'exact').sum()/g(R,'plan').sum():.0%}"),
         ("actual object motion after the solve [mm/s]", lambda R: f"{np.nanmedian(g(R,'act')/g(R,'T')):+.1f}" if np.isfinite(g(R,'act')).any() else "n/a")]
print("| metric | " + " | ".join(c for c, _ in cols) + " |")
print("|---|" + "---|" * len(cols))
for name, f in lines:
    print(f"| {name} | " + " | ".join(f(R) for _, R in cols) + " |")
