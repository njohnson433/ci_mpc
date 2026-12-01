"""(2026-12-01) multi-object C3+ with the fixed LCS scale: one C3 step at the 1345 push-1 start, single vs
+ nearest neighbour, per-mass s vs scale_fixed 0.043, ADMM 3 / 8 / 16. Was: One C3 step at the 1345 push-1 start state: single-object vs + 1 neighbour (pusher contact all / nearest):
predicted pin travel toward the goal, sideways, neighbour motion, ADMM violation, chosen mode / candidate."""
import sys, os, json, math, numpy as np
R = os.path.expanduser('~/franka_ros2_ws/src/ci_mpc')
sys.path.insert(0, R + '/ci_mpc_planner'); sys.path.insert(0, R + '/scripts/isaac'); sys.path.insert(0, R + '/scripts/real')
from ci_mpc_planner import declutter as DC
from ci_mpc_planner.c3plus.c3plus import C3Options
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, quat_yaw, obstacle_discs
from ci_mpc_planner.c3plus.objects import make_object
from push_c3plus import DECLUTTER_CP, DECLUTTER_N
pl = json.load(open(os.path.expanduser('~/ci_mpc_runs/real/mpc_free/pinpush_1345/scan_1/plan.json')))
P = [np.array(p) for p in pl['pins']]; st = pl['steps'][0]; i = st['pin']; tgt = np.array(st['target']); pin = P[i]
others = [p for j, p in enumerate(P) if j != i]
d = (tgt[:2] - pin[:2]) / np.linalg.norm(tgt[:2] - pin[:2])
def make(multi, ee, N, admm=8, rho=1.73, sfix=0.0):
    cp = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
              yaw_symmetry=2 * math.pi, w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=32,
              buffer_distance=0.010, sample_clearance=0.008, obstacle_clearance=0.004, sample_parts=(0,), z_push=0.008, seed=1)
    cp.update(DECLUTTER_CP)
    if multi: cp.update(sample_objects="primary", w_extra=1.0, q_extra=(0.0,) * 4 + (200.0, 200.0, 0.0) + (0.05,) * 6)
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.0029); pp.n_obstacle = 0; pp.ee_contacts = ee
    g = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    c = SamplingC3(g, pp, C3Options(N=N, admm_iter=admm, rho_scale=rho, scale_fixed=sfix), ControllerParams(**cp))
    c.set_obstacles([dd for o in others for dd in obstacle_discs(make_object("pin"), o[0], o[1], o[2], r_min=0.004)])
    c.reset_goal(tgt[:2], float(tgt[2])); return c, g

import time
near = sorted(others, key=lambda o: np.linalg.norm(o[:2] - pin[:2]))[0]
print('gap to nearest neighbour %.1f mm' % (1e3 * DC.min_pin_dist(0, [pin, near])))
for multi in (0, 1):
  for sfix in (0.0, 0.043):
    for admm, rho in ((3, 3.0), (8, 1.73), (16, 1.73)):
      c, g = make(multi, "all", 7, admm, rho, sfix)
      x = np.zeros(NX); x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
      back = max(((q - pin[:2]) @ (-d)) for P_ in DC.pin_polys(pin)[:1] for q in P_)
      x[IPE] = [pin[0] - d[0] * (back + 0.0034), pin[1] - d[1] * (back + 0.0034), 0.008]
      if multi:
          xs = np.zeros(NX + 13); xs[:NX] = x; xs[NX:NX + 4] = quat_yaw(near[2]); xs[NX + 4:NX + 7] = [near[0], near[1], g.h]
          c.set_extras([g]); x = xs
      xg = c._goal_state(x); Q, Rm = c._costs(x, xg)
      t0 = time.time(); cost, plan = c._evaluate(x, Q, Rm, xg); dt = time.time() - t0
      X = np.asarray(plan["X"]); dp = X[-1, 7:9] - X[0, 7:9]; tip = X[-1, 0:2] - X[0, 0:2]
      v = plan.get("viol", [np.nan]); v = v[-1] if len(np.atleast_1d(v)) else np.nan
      nb = 1e3 * np.linalg.norm(X[-1, NX + 4:NX + 6] - X[0, NX + 4:NX + 6]) if multi else float("nan")
      print(f"{'multi' if multi else 'single':6s} s={'fix .043' if sfix else 'per-mass'} admm {admm:2d}: cost {cost:10.0f} viol {v:7.2f} "
            f"pin->goal {1e3*dp@d:6.1f} mm tip->goal {1e3*tip@d:6.1f} mm neighbour {nb:5.1f} mm  {1e3*dt:5.0f} ms")
