"""One-at-a-time hyperparameter sweep around the box baseline (2026-11-04).

Every configuration = baseline + one parameter changed to a low and a high value (x0.1 / x10 where that makes
sense, otherwise the extremes noted below). 3 seeds each; the seed only changes the controller's random sampling.

Every goal starts from the same initial state (--reset-per-goal; runs/sweep_box was the chained-goal version).
Baseline: --preset box (10 x 10 x 6 cm, 0.05 kg, exact model, full 360 deg yaw), impedance low-level controller
(posture stiffness 10), G x 0.1, lockstep, success 1 cm / 0.1 rad, 60 s per goal, fixed 3-goal sequence.
"""
import numpy as np

# 2026-11-04 (third sweep): goals ~23-24 cm from the start (0.50, 0, 0 deg). Earlier sweeps (runs/sweep_box,
# runs/sweep_box_reset) used (0.62, 0.12, 45), (0.45, -0.12, 180), (0.55, 0.05, -90); each sweep stores its own
# goal list in <out>/goals.json, which analyze.py / plot_goals.py / make_report.py read.
GOALS = [(0.62, 0.20, np.radians(45)), (0.45, -0.23, np.radians(180)), (0.40, 0.21, np.radians(-90))]
SEEDS = (0, 1, 2)
TIMEOUT = 60.0
TRAJ_DT = 0.05

BASE_ARGS = ["--preset", "box", "--g-scale", "0.1", "--timeout", str(TIMEOUT), "--traj-dt", str(TRAJ_DT),
             "--quiet", "--set", "cp.pos_tol=0.01", "--reset-per-goal",
             "--goal-seq", *[f"{v:.6f}" for g in GOALS for v in g]]

# (group, parameter label, baseline value, [(level, value label, [--set overrides]), ...])
# Effective G = w_G x g_scale (0.1): baseline 0.02.
SWEEP = [
    ("cost", "w_G_pos (eff.)", "0.02", [("low", "0.002", ["cp.w_G_pos=0.02"]), ("high", "0.2", ["cp.w_G_pos=2.0"])]),
    ("cost", "w_G (eff.)", "0.02", [("low", "0.002", ["cp.w_G=0.02"]), ("high", "0.2", ["cp.w_G=2.0"])]),
    # both phases at once (= w_G and w_G_pos scaled together); added after the far-goal sweep
    ("cost", "g_scale (both phases)", "0.1", [("low", "0.01", ["cp.g_scale=0.01"]),
                                              ("high", "1.0 (= PA)", ["cp.g_scale=1.0"])]),
    ("cost", "g_ratio", "2", [("low", "0.2", ["cp.g_ratio=0.2"]), ("high", "20", ["cp.g_ratio=20.0"])]),
    ("cost", "w_Q_pos", "50", [("low", "5", ["cp.w_Q_pos=5.0"]), ("high", "500", ["cp.w_Q_pos=500.0"])]),
    ("cost", "w_Q", "80", [("low", "8", ["cp.w_Q=8.0"]), ("high", "800", ["cp.w_Q=800.0"])]),
    ("cost", "quat_weight", "1000", [("low", "100", ["cp.quat_weight=100.0"]),
                                     ("high", "10000", ["cp.quat_weight=10000.0"])]),
    ("cost", "w_R_pos", "10", [("low", "1", ["cp.w_R_pos=1.0"]), ("high", "100", ["cp.w_R_pos=100.0"])]),
    ("cost", "w_R", "10", [("low", "1", ["cp.w_R=1.0"]), ("high", "100", ["cp.w_R=100.0"])]),
    # 0.005 < 1 cm success radius: effectively never in the pose phase; 0.5: pose phase from the start
    ("cost", "switch_dist", "0.05", [("low", "0.005", ["cp.switch_dist=0.005"]),
                                     ("high", "0.5", ["cp.switch_dist=0.5"])]),
    # integers / time step: x0.5 / x2 instead of x0.1 / x10
    ("solver", "N", "7", [("low", "4", ["c3.N=4"]), ("high", "14", ["c3.N=14"])]),
    ("solver", "admm_iter", "3", [("low", "1", ["c3.admm_iter=1"]), ("high", "10", ["c3.admm_iter=10"])]),
    # < 1 would shrink G every round; 1 = constant G
    ("solver", "rho_scale", "3", [("low", "1", ["c3.rho_scale=1.0"]), ("high", "30", ["c3.rho_scale=30.0"])]),
    ("solver", "u_lam (u_lam:u_eta)", "1000:1", [("low", "100:1", ["c3.u_lam=50.0"]),
                                                 ("high", "10000:1", ["c3.u_lam=5000.0"])]),
    ("solver", "final_scaling", "1000", [("low", "100", ["c3.final_scaling=100.0"]),
                                         ("high", "10000", ["c3.final_scaling=10000.0"])]),
    ("solver", "dt", "0.075", [("low", "0.0375", ["pp.dt=0.0375"]), ("high", "0.15", ["pp.dt=0.15"])]),
    ("solver", "final_idx", "pusher", [("high", "all 4 contacts", ["c3.final_idx=" + str(tuple(range(16)))])]),
    # fractions <= 1: extremes instead of x10; both phases together
    ("switching", "c3_to_repos_frac", "0.6/0.7", [
        ("low", "0.0 (any better)", ["cp.c3_to_repos_frac=0.0", "cp.c3_to_repos_frac_pos=0.0"]),
        ("high", "0.9 (10x better)", ["cp.c3_to_repos_frac=0.9", "cp.c3_to_repos_frac_pos=0.9"])]),
    ("switching", "repos_to_c3_frac", "0.9/0.5", [
        ("low", "0.0", ["cp.repos_to_c3_frac=0.0", "cp.repos_to_c3_frac_pos=0.0"]),
        ("high", "0.99", ["cp.repos_to_c3_frac=0.99", "cp.repos_to_c3_frac_pos=0.99"])]),
    ("switching", "repos_to_repos_frac", "0.7/0.7", [
        ("low", "0.0", ["cp.repos_to_repos_frac=0.0", "cp.repos_to_repos_frac_pos=0.0"]),
        ("high", "0.97", ["cp.repos_to_repos_frac=0.97", "cp.repos_to_repos_frac_pos=0.97"])]),
    ("switching", "progress_loops", "16", [("low", "2", ["cp.progress_loops=2"]),
                                           ("high", "160", ["cp.progress_loops=160"])]),
    ("switching", "progress_drop", "0.5", [("low", "0.05", ["cp.progress_drop=0.05"]),
                                           ("high", "0.95", ["cp.progress_drop=0.95"])]),
    # extras
    ("sampling", "n_samples_c3", "4", [("low", "1", ["cp.n_samples_c3=1"]), ("high", "16", ["cp.n_samples_c3=16"])]),
    ("goal", "lookahead_step", "0.15", [("low", "0.015", ["cp.lookahead_step=0.015"]),
                                        ("high", "1.5", ["cp.lookahead_step=1.5"])]),
]


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def configs():
    """[(cfg_name, meta, extra_args)] with the baseline first."""
    out = [("baseline", dict(group="baseline", param="baseline", level="base", value="-"), [])]
    for group, param, base, levels in SWEEP:
        for level, value, sets in levels:
            name = f"{slug(param.split(' ')[0])}_{level}"
            extra = [a for s in sets for a in ("--set", s)]
            out.append((name, dict(group=group, param=param, level=level, value=value, base=base, sets=sets), extra))
    return out


def jobs():
    """Baseline seeds first, then seed-major so every configuration gets one seed early."""
    cf = configs()
    return [(name, meta, extra, s) for s in SEEDS for name, meta, extra in cf]


if __name__ == "__main__":
    cf = configs()
    print(f"{len(cf)} configurations x {len(SEEDS)} seeds = {len(cf) * len(SEEDS)} runs")
    for name, meta, extra in cf:
        print(f"  {name:28s} {meta['group']:9s} {meta['param']:22s} {meta['value']:18s} {' '.join(extra)}")
