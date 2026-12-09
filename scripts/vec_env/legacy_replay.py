"""SECONDARY spike check: replay an EXISTING S1 run (Euler ts_p*, only traj.npz at 20 Hz) in the vectorized env.

The old logs have no MpcCommand stream, so commands are RECONSTRUCTED as push_c3plus.publish() would have built them:
set-point p = linear interpolation of the logged 20 Hz `pd` (planner frame), velocity = its slope, hand yaw = the logged
`psi` through the --max-rot-speed limiter at --cmd-rate, TCP = p + table_z - R_yaw(psi) z * pusher_offset, fixed push
gains (push_gains_Dhalf.yaml), integral on in "hold" (mode -1), feed-forward = logged ff; one command per 60 Hz frame
(the /clock granularity), arriving at the first physics step of the frame. Start state: logged q at the first sample,
dq = 0, pins at rest at their logged poses. Compared at the 20 Hz samples: planner EE point (traj `ee`), all pins.
What this measures: the vec env + the 20 Hz reconstruction together, NOT the vec env alone (see the primary replay).

    OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab/.venv/bin/python scripts/vec_env/legacy_replay.py \
        --runs ~/ci_mpc_runs/isaac_euler/ts_p{1,2,3}/PDGc3pR1844s04/s0 --out ~/ci_mpc_runs/vec_env/legacy
"""
import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--config", default="PDGc3pR1844s04")
ap.add_argument("--scene", type=int, default=0)
ap.add_argument("--ref-settings", default=os.path.expanduser(
    "~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s0/physics_settings.json"))
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cic_torch import BatchedCIC, PinModel  # noqa: E402
from metrics import tips  # noqa: E402
from s1_vec_scene import S1VecScene  # noqa: E402

K_FIX = [2500.0, 2500.0, 2500.0, 130.0, 130.0, 45.0]
D_FIX = [168.5, 107.0, 115.5, 3.2, 5.6, 3.4]


def R_yaw(psi):
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def mat_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def all_pins(tj, k, target):
    """(5, 3) x y yaw of every pin (declutter index order) at traj sample k; target = pushed pin of that goal."""
    clut = list(tj["clutter"][k])
    out = []
    for i in range(1 + len(clut)):
        if i == target:
            out.append([tj["obj"][k][0], tj["obj"][k][1], tj["yaw"][k]])
        else:
            out.append(list(clut.pop(0)))
    return np.array(out)


def build(run):
    tj = np.load(os.path.join(run, "traj.npz"))
    sm = json.load(open(os.path.join(run, "summary.json")))
    ar = sm["args"]
    goal_pin = [p["pin"] for p in sm["declutter"]["pushes"]]
    t, pd, psi = tj["t"], tj["pd"], tj["psi"]
    tz, off, rmax, rate = ar["table_z"], ar["pusher_offset"], ar["max_rot_speed"], ar["cmd_rate"]
    tf = np.arange(t[0], t[-1], 1.0 / 60.0)                      # frame times
    P = np.stack([np.interp(tf, t, pd[:, i]) for i in range(3)], 1)
    V = np.zeros_like(P)
    idx = np.clip(np.searchsorted(t, tf, side="right") - 1, 0, len(t) - 2)
    V[:] = (pd[idx + 1] - pd[idx]) / (t[idx + 1] - t[idx])[:, None]
    # yaw limiter at cmd_rate (publishes between frames catch up: rate / 60 limiter steps per frame)
    psi_h = psi[idx]
    out, pc = np.empty(len(tf)), None
    for i, p in enumerate(psi_h):
        for _ in range(int(round(rate / 60))):
            pc = p if pc is None else pc + float(np.clip(wrap(p - pc), -rmax / rate, rmax / rate))
        out[i] = pc
    rows = []
    for i in range(len(tf)):
        R = R_yaw(out[i])
        tcp = P[i] + [0, 0, tz] - R[:, 2] * off
        mode = tj["mode"][idx[i]]
        ff = tj["ff"][idx[i]]
        rows.append(np.r_[tf[i], tcp, mat_to_quat(R), V[i], 0, 0, 0, ff, 0, 0, 0, K_FIX, D_FIX, float(mode == -1)])
    pins0 = all_pins(tj, 0, goal_pin[0])
    return dict(tj=tj, cmds=np.array(rows), q0=tj["q"][0], pins0=pins0, goal_pin=goal_pin, t=t)


def main():
    os.makedirs(a.out, exist_ok=True)
    R = [build(r) for r in a.runs]
    n = len(R)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device="cuda:0"))
    sc = S1VecScene(sim, n, config=a.config, scene=a.scene, ref_settings=a.ref_settings, stacked=True)
    sim.reset()
    sc.post_reset()
    ids = torch.arange(n)
    q0 = torch.zeros(n, sc.D, dtype=torch.float64)
    q0[:, :7] = torch.as_tensor(np.stack([r["q0"] for r in R]))
    sc.set_arm_state(ids, q0, torch.zeros(n, sc.D, dtype=torch.float64))
    poses = np.zeros((n, sc.P, 7))
    for i, r in enumerate(R):
        for j, (x, y, yw) in enumerate(r["pins0"]):
            poses[i, j] = [x, y, 0.205, 0, 0, np.sin(yw / 2), np.cos(yw / 2)]
    sc.set_pins(ids, torch.as_tensor(poses), torch.zeros(n, sc.P, 6, dtype=torch.float64))
    ctrl = BatchedCIC(n)
    ctrl.activate(ids, q0[:, :7], torch.zeros(n, 7, dtype=torch.float64),
                  q_posture=torch.as_tensor(np.tile([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4], (n, 1))))
    L = max(len(r["cmds"]) for r in R)
    recs = [dict(t=[], q=[], pins=[]) for _ in R]
    t_w = time.time()
    for f in range(L):
        live = np.array([f < len(r["cmds"]) for r in R])
        rows = np.stack([r["cmds"][min(f, len(r["cmds"]) - 1)] for r in R])
        tt = lambda c: torch.as_tensor(rows[:, c], dtype=torch.float64)  # noqa: E731
        m = torch.as_tensor(live)
        ctrl.command(m, pose_p=tt(slice(1, 4)), pose_q_xyzw=tt(slice(4, 8)), twist=tt(slice(8, 14)),
                     wrench=tt(slice(14, 20)), stiffness=tt(slice(20, 26)), damping=tt(slice(26, 32)), integral=tt(32))
        for s in range(4):
            tau = ctrl.step(sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu(),
                            new_cmd_mask=m if s == 0 else torch.zeros(n, dtype=torch.bool))
            sc.set_effort(tau)
            sim.step(render=False)
        q, pp = sc.q().cpu().numpy(), sc.pin_poses().cpu().numpy()
        for i, r in enumerate(R):
            if live[i]:
                recs[i]["t"].append(r["cmds"][f, 0] + 1.0 / 60)
                recs[i]["q"].append(q[i, :7])
                recs[i]["pins"].append(pp[i])
        if f % 1200 == 0:
            print(f"[legacy] frame {f}/{L} wall {time.time() - t_w:.0f} s", flush=True)
    model = PinModel()
    res = []
    for i, (run, r, rc) in enumerate(zip(a.runs, R, recs)):
        tj = r["tj"]
        tv = np.array(rc["t"])
        tip_v = tips(model, np.array(rc["q"]))
        # compare at the 20 Hz samples (nearest vec frame at or after the sample time)
        j = np.clip(np.searchsorted(tv, tj["t"] - 1e-9), 0, len(tv) - 1)
        ee_ref = tj["ee"] + [0, 0, 0.2]
        e = np.linalg.norm(tip_v[j] - ee_ref, axis=1) * 1e3
        # final pins (last sample): all 5, declutter order
        g_last = int(tj["goal"][-1])
        pr = all_pins(tj, len(tj["t"]) - 1, r["goal_pin"][g_last])
        pv = np.array(rc["pins"])[j[-1]]
        yv = 2 * np.arctan2(pv[:, 5], pv[:, 6])
        dpos = np.linalg.norm(pv[:, :2] - pr[:, :2], axis=1) * 1e3
        dyaw = np.abs(wrap(yv - pr[:, 2]))
        res.append(dict(run=run, sim_s=float(tj["t"][-1] - tj["t"][0]), tip_median_mm=float(np.median(e)),
                        tip_p95_mm=float(np.percentile(e, 95)), tip_max_mm=float(e.max()),
                        tip_p95_first10s_mm=float(np.percentile(e[tj["t"] - tj["t"][0] < 10], 95)),
                        final_pin_pos_mm=np.round(dpos, 1).tolist(), final_pin_yaw_rad=np.round(dyaw, 3).tolist()))
        print(json.dumps(res[-1]), flush=True)
    json.dump(res, open(os.path.join(a.out, "legacy_metrics.json"), "w"), indent=1)
    app.close()


if __name__ == "__main__":
    main()
