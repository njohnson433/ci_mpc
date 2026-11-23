"""C3+ plan sensitivity at logged robot states: planned tip direction under tracker-sized pin pose perturbations."""
import sys, json, math, numpy as np
R = "/home/njohnson/franka_ros2_ws/src/ci_mpc"
sys.path[:0] = [R + "/ci_mpc_planner", R + "/scripts/isaac", R + "/scripts/real", R + "/scripts/rl"]
from ci_mpc_planner import declutter as DC
from ci_mpc_planner.c3plus.c3plus import C3Options
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, NX, ObjectGeometry, PlannerParams, quat_yaw, obstacle_discs
from ci_mpc_planner.c3plus.objects import make_object
import push_c3plus as pc

def make(others, target):
    cp = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
              yaw_symmetry=2 * math.pi, w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=48,
              progress_drop=0.1, buffer_distance=0.010, sample_clearance=0.008, obstacle_clearance=0.004,
              sample_parts=(0,), z_push=0.008, seed=1, c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9)
    cp.update(pc.DECLUTTER_CP)
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0031); pp.n_obstacle = 0
    g = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    c = SamplingC3(g, pp, C3Options(N=pc.DECLUTTER_N, admm_iter=8, rho_scale=1.73), ControllerParams(**cp))
    c.set_obstacles([d for o in others for d in obstacle_discs(make_object("pin"), o[0], o[1], o[2], r_min=0.004)])
    c.reset_goal(np.array(target[:2]), float(target[2])); c.mode = "c3"
    return c, g

def plan_dir(c, g, tip, vtip, pin):
    x = np.zeros(NX); x[IPE] = tip; x[IVE] = vtip; x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
    xg = c._goal_state(x); Q, Rm = c._costs(x, xg); L = c.fac.build(x)
    p = c.c3.solve(L, x, Q, Rm, Q, xg)
    X = np.asarray(p["X"]); d = X[3][IPE][:2] - tip[:2]
    return d, float(L.phi[0]), p["viol"][-1], X[-1][IPO][:2] - pin[:2]

def main():
    rng = np.random.default_rng(0)
    rows = []
    for run, k in (("pinpush_1640_2", 1), ("pinpush_1640_2", 3), ("pinpush_1619", 1), ("pinpush_1619", 2), ("pinpush_1619", 3)):
        D = f"/home/njohnson/ci_mpc_runs/real/mpc_free/{run}/push_{k}"
        s = json.load(open(D + "/summary.json")); z = np.load(D + "/traj.npz", allow_pickle=True)
        others = [np.array(o, float) for o in s["others"]]; tg = s["declutter"]["target"]
        c, g = make(others, tg)
        t, m, ee, o, yw = z["t"], z["mode"], z["ee"], z["obj"], z["yaw"]
        ix = np.where((m == 0) & (ee[:, 2] < 0.012))[0]
        for i in ix[len(ix) // 5::max(1, len(ix) // 4)][:4]:
            pin = np.array([o[i, 0], o[i, 1], yw[i]]); tip = ee[i].copy(); tip[2] = 0.008
            v = (ee[min(i + 1, len(t) - 1)] - ee[max(i - 1, 0)]) / max(t[min(i + 1, len(t) - 1)] - t[max(i - 1, 0)], 1e-3)
            u = np.array(tg[:2]) - pin[:2]; u /= np.linalg.norm(u)
            dirs, pins = [], []
            d0, gap0, viol0, pm0 = plan_dir(c, g, tip, v, pin)
            for _ in range(12):
                pp_ = pin + np.r_[rng.normal(0, 0.0005, 2), rng.normal(0, math.radians(1))]
                d, _, _, pm = plan_dir(c, g, tip, v, pp_)
                dirs.append(d); pins.append(pm)
            dirs = np.array(dirs); n = np.linalg.norm(dirs, axis=1)
            ang = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
            Rbar = abs(np.mean(np.exp(1j * np.radians(ang))))
            side = (pin[:2] - tip[:2]) @ u / (np.linalg.norm(pin[:2] - tip[:2]) + 1e-9)
            pin_along = np.array(pins) @ u * 1e3
            rows.append((Rbar, np.median(n) * 1e3))
            print(f"{run} p{k} t {t[i]-t[ix[0]]:5.1f}s | tip side cos {side:+.2f} gap {1e3*gap0:4.1f} mm viol {viol0:5.2f} | planned tip move in 0.23 s: nominal {1e3*np.linalg.norm(d0):4.1f} mm "
                  f"toward-goal {1e3*(d0@u):+5.1f} | perturbed 0.5mm/1deg: |d| median {np.median(n)*1e3:4.1f} mm, direction consistency {Rbar:.2f}, "
                  f"toward-goal range {1e3*np.min(dirs@u):+.1f}..{1e3*np.max(dirs@u):+.1f} mm | planned pin along goal {np.min(pin_along):+.1f}..{np.max(pin_along):+.1f} mm", flush=True)
    R_ = np.array(rows); print(f"\nmedian direction consistency {np.median(R_[:,0]):.2f} (1 = same direction for all perturbations, 0 = random)")

if __name__ == "__main__":
    main()
