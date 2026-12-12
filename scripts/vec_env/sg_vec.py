"""vec_env: closed-loop S1 plain lockstep in N vectorized envs (shared s1_episode / s1_planner, C3+ in a process pool).

Mirrors push_c3plus.py s1_lockstep() (the pipeline's loop, 2026-12-12: plain lockstep at 100 Hz) per env:
  control tick = one physics step = EpisodeConfig.physics_dt (PHYSICS_HZ of the config, 100 Hz); the controller runs at
  the same rate (BatchedCIC dt = physics dt, as ros2_control update_rate = physics Hz); per tick: true state ->
  Episode.step(); any
  GoalRequest / PlanRequest is answered BEFORE physics advances (global lockstep: all requests of a tick are solved in
  parallel, one planner process per env; requests can chain: set_goal may lead straight to a PlanRequest); the tick's
  PusherCommand goes to the torch impedance controller as the pipeline's publish() builds the MpcCommand (TCP = tip +
  table z - R_yaw z * pusher_offset, quaternion of R_yaw(yaw), twist = (v, 0), wrench = (ff, 0), fixed K / D of
  PUSH_FIXED_GAINS, integral flag) and is applied in the tick's physics step.
Jobs: slots.py queues (scene, seed, config); each job starts with a per-env reset (arm home, pins at the scene layout,
controller re-activated, 1 s settle with the arm holding home), then Episode.reset(state). Scene geometry is authored once
(one scene per launch); every job of a launch must use that scene.

Outputs <out>/: manifest.json (slots), per job <config>/s<scene>_seed<seed>_slot<k>_o<order>/{attempts,cycles,series,
goals,approach}.csv + traj.npz (pins + pusher per tick, float32) + run_config.json; timing.json for the whole launch.

    OMNI_KIT_ACCEPT_EULA=YES ~/IsaacLab/.venv/bin/python scripts/vec_env/sg_vec.py --config PDS1p --scene 1 --n 16
"""
import os as _os
import sys as _sys
_ENV = {"OPENBLAS_CORETYPE": "Haswell",                  # numpy's OpenBLAS: same kernels on every machine (Euler AMD nodes
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}   # pick AVX-512 otherwise); 1 thread
if any(_os.environ.get(k) != v for k, v in _ENV.items()):     # must be set before Python loads numpy -> re-exec with them
    _os.environ.update(_ENV)
    _os.execv(_sys.executable, [_sys.executable] + _sys.argv)
import argparse
import ast
import csv
import math
import json
import os
import platform
import sys
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="PDS1p")
ap.add_argument("--scene", type=int, default=1)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--seeds", default="", help="comma list: one job per seed (default: the scene index, as the batch)")
ap.add_argument("--repeat", type=int, default=0, help="each job this many times (same job in many slots); 0 = n / jobs")
ap.add_argument("--jobs", default="", help="json file: list of {config, scene, seed[, max_goals, budget]} (H1 launches): "
                "configs and scenes may differ per job if they share the physics set-up (checked); slots by slots.assign")
ap.add_argument("--part", default="", help="i/P: this process runs jobs[i::P] of --jobs (several lockstep processes per "
                "GPU: a plan call blocks only its own process's envs)")
ap.add_argument("--skip-done", action="store_true", help="--layout h1: skip jobs whose run dir has summary.json")
ap.add_argument("--layout", default="vec", choices=["vec", "h1"], help="h1: job dirs <out>/<config>/s<seed> "
                "(+ summary.json, run_config args) as push_c3plus stop_and_go writes them (label_sg.py / collect)")
ap.add_argument("--queue", default="", help="explicit slot queues as json [[{seed..}, ..], ..] (history test)")
ap.add_argument("--budget", type=float, default=0.0, help="sim s per job (0 = the runner's declutter budget)")
ap.add_argument("--max-goals", type=int, default=-1, help="-1 = the runner's --declutter")
ap.add_argument("--settle", type=float, default=1.0, help="sim s at home after a (re)set, before the episode")
ap.add_argument("--workers", type=int, default=0, help="planner processes (0 = n)")
ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/vec_env/sg"))
ap.add_argument("--tag", default="")
ap.add_argument("--set", action="append", default=[], help="planner override grp.key=value, e.g. c3.qp_solver=hpipm")
ap.add_argument("--reset-park", type=int, default=1, help="1 (default): per-env reset parks the pins 2 m above the table for one tick "
                "(table contacts break, PhysX's cached contact / friction state goes) before writing the layout")
ap.add_argument("--profile", action="store_true", help="cProfile the Episode calls; step() time per episode phase")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if os.path.exists(os.path.expanduser("~/.ci_mpc_robot.lock")):     # robot workstation: no Isaac while the robot runs
    sys.exit("sg_vec: ~/.ci_mpc_robot.lock exists (robot in use): not starting")
args.headless = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "ci_mpc_planner"))
import slots as SL  # noqa: E402
from c3_pool import C3Pool  # noqa: E402
from cic_torch import BatchedCIC, Q_HOME  # noqa: E402
from s1_vec_scene import S1VecScene  # noqa: E402
from vec_cfg import run_config  # noqa: E402
from ci_mpc_planner import s1_episode as SE  # noqa: E402
from ci_mpc_planner import s1_planner as SP  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams  # noqa: E402


def R_yaw(psi):
    """push_c3plus.R_yaw: hand pointing down, hand x = (cos psi, sin psi, 0)."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def mat_to_quat(R):
    """push_c3plus.mat_to_quat (x, y, z, w)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def read_gains(path):
    K = D = None
    for ln in open(path):
        t_ = ln.split("#")[0].strip()
        if t_.startswith("stiffness:"):
            K = [float(v) for v in json.loads(t_.split(":", 1)[1])]
        elif t_.startswith("damping:"):
            D = [float(v) for v in json.loads(t_.split(":", 1)[1])]
    return K, D


class Job:
    """one (scene, seed, config) episode in one slot: the pipeline's EpisodeConfig / goal setter / planner cfg."""

    def __init__(self, spec, R, kinds, masses, dt, out_root, digest):
        self.kinds, self.masses = list(kinds), list(masses)
        a, cfg = R["a"], R["cfg"]
        self.spec, self.a = spec, a
        # planner-call logging (push_c3plus --sg-diag): {req, pre_v, plan, state} per call -> diag_requests.pkl
        self.diag = [] if spec.get("diag") else None
        self.dg = dict(plan=None, t0=None, nk=0, pre_v=None)
        over_cp = cfg["over"]["cp"]
        z_push = ControllerParams(**over_cp).z_push
        dt_tick = dt                                                # one physics step (plain lockstep)
        max_goals = a.declutter if args.max_goals < 0 else args.max_goals
        max_goals = int(spec.get("max_goals", max_goals))           # per-job override (history jobs, --queue)
        self.cfg_e = SE.EpisodeConfig(
            t_limit=a.timeout, K=a.sg_k, physics_dt=dt_tick, control_dt=dt_tick, diag=bool(spec.get("diag")),
            table_z=a.table_z, z_push=z_push, start=tuple(a.start), retract_z=max(a.start[2], 0.10), yaw_air=a.yaw_air,
            max_speed_z=a.max_speed_z, max_rot_speed=a.max_rot_speed, ff_force=a.ff_force == "on", ff_max=a.ff_max,
            obs_pos_std=a.obs_pos_std, obs_yaw_std=a.obs_yaw_std, clutter_snapshot=bool(a.multi_static),
            ee_radius=a.ee_radius, seed=a.seed + 7919 * getattr(a, "sg_rep", 0), max_goals=max_goals,
            first_contact=a.sg_first_contact, hand_yaw_rule=a.sg_hand_yaw)
        # first contact "runner": ApproachRequests answered by s1_planner.RobotApproach in the env's pool worker, built
        # with push_c3plus stop_and_go's arguments
        self.ap_args = None
        if a.sg_first_contact == "runner":
            import ci_mpc_planner as _cmp2
            cpe = ControllerParams(**over_cp)
            tool_ = a.sg_tool or os.path.join(os.path.dirname(_cmp2.__file__), "..", "config", "robot_tool_1040.yaml")
            self.ap_args = ((a.ee_radius, cpe.sample_clearance, cpe.ws_lo, cpe.ws_hi),
                            dict(table_z=a.table_z, start_head=a.sg_start_head, kinds=list(kinds),
                                 sample_parts=tuple(cpe.sample_parts),       # as push_c3plus (generalized approach rule)
                                 yaw=dict(urdf=a.urdf, pusher_offset=a.pusher_offset, tool=tool_)
                                 if a.sg_hand_yaw == "cost" else None))
        dreg = [float(v) for v in a.declutter_region.split(",")]
        # goal setter: runs in the env's pool worker (gs_init / gs_next / gs_report), same constructor arguments
        self.gs_args = dict(margin=a.grasp_margin, region=tuple(dreg), select=a.declutter_select, tool_r=a.ee_radius,
                            keep_free=a.keep_free, w_sep=a.w_sep, r_cap=a.sep_cap, table_z=a.table_z,
                            max_pushes=max_goals)
        self.meta = dict(run=args.tag or "vec", config=spec["config"], slot=spec["slot"], order=spec["order"],
                         job=spec["job"], scene=spec["scene"], manifest=digest, sim="vec")
        self.ep = SE.Episode(self.cfg_e, kinds, scene_id=f"s{spec['scene']}", meta=self.meta)
        # planner: the runner's cfg, eval_workers 0 (one process per env; plans identical, test_c3_det.py)
        self.pcfg = dict(cfg, over={**cfg["over"], "cp": {**over_cp, "eval_workers": 0}})
        for s_ in args.set:                                          # --set grp.key=value (as push_c3plus --set)
            k_, v_ = s_.split("=", 1)
            grp, key = k_.split(".", 1)
            try:
                v_ = ast.literal_eval(v_)
            except (ValueError, SyntaxError):
                pass
            self.pcfg["over"] = {**self.pcfg["over"], grp: {**self.pcfg["over"][grp], key: v_}}
        self.init_args = (self.pcfg, kinds, masses, vars(a))
        self.logs = {k: [] for k in ("attempts", "cycles", "series", "goals", "approach")}
        self.dir = (os.path.join(out_root, spec["config"], f"s{spec['seed']}") if args.layout == "h1" else
                    os.path.join(out_root, spec["config"], f"s{spec['scene']}_seed{spec['seed']}_slot{spec['slot']}_o{spec['order']}"))
        self.budget = float(spec.get("budget", 0)) or args.budget or a.declutter_budget
        self.traj = []
        self.t_start = None
        self.n_plans = 0

    def write(self, extra):
        os.makedirs(self.dir, exist_ok=True)
        if self.diag:                                   # push_c3plus --sg-diag format (C3Planner.restore + plan replays)
            import pickle
            pickle.dump(dict(planner_cfg=self.pcfg, kinds=self.kinds, masses=self.masses, args=vars(self.a),
                             K=self.cfg_e.K, cycles=self.diag, sim="vec", config=self.spec["config"],
                             scene=self.spec["scene"], seed=self.spec["seed"]),
                        open(os.path.join(self.dir, "diag_requests.pkl"), "wb"))
        for name, rows in self.logs.items():
            cols = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(self.dir, f"{name}.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        if self.traj:
            T = np.array([r[0] for r in self.traj])
            np.savez_compressed(os.path.join(self.dir, "traj.npz"), t=T,
                                pins=np.array([r[1] for r in self.traj], np.float32),
                                pusher=np.array([r[2] for r in self.traj], np.float32))
        att = self.logs["attempts"]
        json.dump(dict(protocol="h1 s1-lockstep (plain lockstep, 2026-12-12)", sim="vec", spec=self.spec,
                       config=self.spec["config"], episode=dict(self.cfg_e.__dict__), physics_dt=self.cfg_e.physics_dt,
                       physics_steps_per_tick=1,
                       K=self.cfg_e.K, kinds=self.kinds, masses=self.masses, planner_cfg=self.pcfg,
                       args=vars(self.a), runner_args=vars(self.a), host=platform.node(), executor="vec",
                       openblas_coretype=os.environ.get("OPENBLAS_CORETYPE"), n_attempts=len(att),
                       n_success=int(sum(bool(r["success"]) for r in att)), n_plans=self.n_plans, massprops=MASSPROPS.get("bodies"),
                       exec_env=exec_env(), **extra),
                  open(os.path.join(self.dir, "run_config.json"), "w"), indent=1, default=str)
        json.dump(dict(args=vars(self.a), s1_lockstep=True, physics_dt=self.cfg_e.physics_dt, sim="vec", n_attempts=len(att),
                       n_success=int(sum(bool(r["success"]) for r in att)),
                       results=[dict(goal=r["attempt_idx"], success=r["success"], time=r["clock_end"],
                                     pos_err=r["pos_err_final"] * 1e-3, ang_err=r["yaw_err_final"]) for r in att]),
                  open(os.path.join(self.dir, "summary.json"), "w"), indent=1, default=float)


def exec_env():
    """where the run executed (user 2026-12-11: launches spread over Slurm partitions / GPU types): partition, job, GPU."""
    if "gpu" not in EXEC:
        try:
            import torch
            EXEC["gpu"] = torch.cuda.get_device_name(0)
        except Exception as e:  # noqa: BLE001
            EXEC["gpu"] = f"unknown ({type(e).__name__})"
    return dict(partition=os.environ.get("SLURM_JOB_PARTITION"), slurm_job=os.environ.get("SLURM_JOB_ID"),
                array_job=os.environ.get("SLURM_ARRAY_JOB_ID"), array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                gpu=EXEC["gpu"])


EXEC = {}
LAYOUT_KEYS = ("PUSH_CLUTTER", "PUSH_XY", "PUSH_YAW")
MASSPROPS = {}                                          # runtime PhysX mass / inertia per body (env 0), filled at start


def check_massprops(sc, kinds, masses):
    """Runtime mass / diagonal inertia of every body, as PhysX resolved them from the authored MassAPI mass (inertia
    from the collider at uniform density). Fails the launch if a body's mass differs from its configured mass, if envs
    differ, or if bodies of one kind have different inertia / mass (geometry-only)."""
    out = []
    for j, v in enumerate(sc.pins):
        T_ = lambda x: (x.cpu() if torch.is_tensor(x) else torch.as_tensor(x.numpy())).double()   # noqa: E731 (warp)
        m = T_(v.get_masses()).reshape(-1)
        I = T_(v.get_inertias()).reshape(m.shape[0], -1)
        assert (m - m[0]).abs().max() < 1e-6 * max(1.0, float(m[0])), f"body {j}: mass differs across envs"
        assert (I - I[0]).abs().max() <= 1e-6 * float(I[0].abs().max()), f"body {j}: inertia differs across envs"
        if masses[j] is not None:
            assert abs(float(m[0]) - float(masses[j])) <= 1e-6 * float(masses[j]), \
                f"body {j} ({kinds[j]}): runtime mass {float(m[0])} != configured {masses[j]}"
        Id = I[0].reshape(3, 3).diagonal() if I.shape[1] == 9 else I[0]
        out.append(dict(kind=kinds[j], mass=float(m[0]), inertia_diag=Id.tolist(),
                        inertia_per_kg=(Id / m[0]).tolist()))
    for k in set(kinds):
        r = torch.tensor([o["inertia_per_kg"] for o in out if o["kind"] == k])
        assert (r - r[0]).abs().max() <= 1e-4 * float(r[0].abs().max()), f"{k}: inertia / mass differs between bodies"
    MASSPROPS["bodies"] = out
    return out


PHYS_ARGS = ("object", "mass", "pusher_offset", "table_z", "urdf")


def _layout_from_env(env, z, kinds, masses):
    """(P, 7) env-local x y z qx qy qz qw of the bodies push_scene.add_objects authors from env (slider at PUSH_XY /
    PUSH_YAW, clutter "kind:x,y,yaw_deg[:mass]"); z per body from the authored template (same kinds -> same height)."""
    xy = [float(v) for v in env.get("PUSH_XY", "0.55,-0.15").split(",")]
    B = [(kinds[0], xy[0], xy[1], float(env.get("PUSH_YAW", 90.0)), masses[0])]
    for item in [c for c in (env.get("PUSH_CLUTTER") or "").split(";") if c.strip()]:
        f = item.strip().split(":")
        cx, cy, cyaw = (float(v) for v in f[1].split(","))
        B.append((f[0], cx, cy, cyaw, float(f[2]) if len(f) > 2 else None))
    if len(B) != len(z):
        return None, [b_[0] for b_ in B], [b_[4] for b_ in B]
    L = torch.zeros(len(B), 7, dtype=torch.float64)
    for j, (k, x, y, yaw, _) in enumerate(B):
        h = math.radians(yaw) / 2
        L[j] = torch.tensor([x, y, float(z[j]), 0.0, 0.0, math.sin(h), math.cos(h)], dtype=torch.float64)
    return L, [b[0] for b in B], [b[4] for b in B]


def scene_layouts(Rs, R0, authored, kinds, masses):
    """-> ({(config, scene): (P, 7) layout}, None) if every job shares the authored physics set-up (env without the layout
    keys, the physics-relevant args, body kinds / count / clutter masses), else (None, reason)."""
    def key(R):
        env = {k: v for k, v in R["env"].items() if k not in LAYOUT_KEYS}
        return env, {k: getattr(R["a"], k, None) for k in PHYS_ARGS}
    k0 = key(R0)
    out = {}
    for (c, sc_, _), R in Rs.items():
        if key(R) != k0:
            e0, e1 = k0, key(R)
            d = {k: (e0[0].get(k), e1[0].get(k)) for k in set(e0[0]) | set(e1[0]) if e0[0].get(k) != e1[0].get(k)}
            d.update({k: (e0[1][k], e1[1][k]) for k in PHYS_ARGS if e0[1][k] != e1[1][k]})
            return None, f"job ({c}, scene {sc_}) needs a different physics set-up than the authored one: {d}"
        L, kk, mm = _layout_from_env(R["env"], authored[:, 2], kinds, masses)
        if L is None:
            return None, f"job ({c}, scene {sc_}): {len(kk)} bodies, the authored scene has {len(kinds)} (group by body count)"
        mm = [m if m is not None else masses[j] for j, m in enumerate(mm)]
        if len(kk) != len(kinds) or kk[1:] != kinds[1:] or mm[1:] != [float(m) for m in masses[1:]]:
            return None, f"job ({c}, scene {sc_}): bodies {kk} / {mm} differ from the authored {kinds} / {masses}"
        out[(c, sc_)] = L
    return out, None


def main():
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    n = args.n
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.scene]
    if args.jobs:
        J = json.load(open(args.jobs))
        jobs = [dict(config=j["config"], scene=int(j["scene"]), seed=int(j.get("seed", j["scene"])),
                     **{k: j[k] for k in ("max_goals", "budget", "role", "diag") if k in j}) for j in J]
        if args.part:
            i_, P_ = map(int, args.part.split("/"))
            jobs = jobs[i_::P_]
        if args.skip_done and args.layout == "h1":
            n0_ = len(jobs)
            jobs = [j for j in jobs if not os.path.exists(os.path.join(args.out, j["config"], f"s{j['seed']}",
                                                                       "summary.json"))]
            print(f"[sg] --skip-done: {n0_ - len(jobs)} of {n0_} jobs already done", flush=True)
        if not jobs:
            print("[sg] no jobs left", flush=True)
            os._exit(0)
        n = min(n, len(jobs))
        plan = SL.assign(jobs, n)
    elif args.queue:
        Q = json.loads(args.queue)
        plan = [dict(scene=args.scene, seed=int(j["seed"]), config=args.config, slot=s, order=o, job=10_000 + 100 * s + o,
                     **{k: j[k] for k in ("max_goals", "budget", "role") if k in j})
                for s, q in enumerate(Q) for o, j in enumerate(q)]
        assert len(Q) == n
    else:
        rep = args.repeat or max(1, n // len(seeds))
        jobs = [dict(scene=args.scene, seed=sd, config=args.config, rep=r) for sd in seeds for r in range(rep)]
        js = sorted(jobs, key=lambda j: (j["config"], j["scene"], j["seed"], j["rep"]))
        plan = [dict(j, slot=i % n, order=i // n, job=i) for i, j in enumerate(js)]
    queues = SL.queues(plan, n)
    digest = SL.digest(plan)
    SL.write_manifest(os.path.join(out, "manifest.json"), plan, n,
                      extra=dict(config=args.config, scene=args.scene, tag=args.tag, jobs_file=args.jobs or None))
    print(f"[sg] {len(plan)} jobs on {n} slots (manifest {digest}); queue lengths {[len(q) for q in queues]}", flush=True)

    jk = lambda p: (p["config"], p["scene"], p["seed"])          # noqa: E731
    Rs = {k: run_config(*k) for k in sorted({jk(p) for p in plan})}
    R0 = Rs[jk(plan[0])]
    base_cfg, base_scene = plan[0]["config"], plan[0]["scene"]      # the scene authored for every env (geometry)
    a0 = R0["a"]
    # physics rate: the config's PHYSICS_HZ (c3plus_batch: every S1 config = 1 / EpisodeConfig.physics_dt), one physics
    # step per control tick; every job of the launch must use the same rate (checked via the env in scene_layouts)
    hz = float(R0["env"].get("PHYSICS_HZ") or 0)
    assert hz > 0, f"{plan[0]['config']}: no PHYSICS_HZ in the config env (plain lockstep needs it)"
    dt = 1.0 / hz
    assert abs(dt - SE.EpisodeConfig().physics_dt) < 1e-12, (dt, SE.EpisodeConfig().physics_dt)
    K_fix, D_fix = read_gains(R0["env"]["PUSH_FIXED_GAINS"])

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cuda:0"))
    # reference PhysicsScene settings: the single-env pipeline's (dumped at 240 Hz); at another rate a copy with
    # physxScene:timeStepsPerSecond = hz, everything else unchanged (headless_impedance_sim --physics-hz sets only that)
    ref = os.path.join(HERE, "ref", f"physics_settings_{int(round(hz))}hz.json")
    sc = S1VecScene(sim, n, config=base_cfg, scene=base_scene, ref_settings=ref, stacked=True)
    print("[sg] physics scene diff vs reference:", sc.settings_diff, "| GPU capacities:", sc.gpu_capacities, flush=True)
    sim.reset()
    sc.post_reset()
    P_ = sc.P
    # kinds / masses as push_c3plus stop_and_go: [--object, clutter kinds], [--mass, clutter masses] (object.json)
    kinds = [a0.object] + list(sc.clutter_kinds)
    masses = [a0.mass] + list(sc.clutter_masses)
    assert len(kinds) == P_, (kinds, P_)
    mp_ = check_massprops(sc, kinds, masses)
    print(f"[sg] massprops (env 0): " + "; ".join(f"{o['kind']} m {o['mass']:.6g} kg I/m {[round(x, 8) for x in o['inertia_per_kg']]}"
                                                for o in mp_[:2]) + f" ... ({len(mp_)} bodies)", flush=True)
    if len(set(kinds)) > 1 or kinds[0] != "pin":
        # declutter keeps per-object-type state at module level (interface point 8) and a pool worker serves several
        # envs: one object type per launch
        assert len({k_ for k_ in kinds}) == 1, f"one object type per launch (vec pool): {kinds}"
    ids = torch.arange(n)
    qh = torch.zeros(n, sc.D, dtype=torch.float64)
    qh[:, :7] = torch.tensor(Q_HOME, dtype=torch.float64)
    pins0 = sc.authored_poses[None].repeat(n, 1, 1)     # authored layout (USD, before any physics step)
    layouts, why_ = scene_layouts(Rs, R0, pins0[0], kinds, masses)
    assert why_ is None, why_
    # the authored scene must come out of the same formula (z, yaw-quaternion convention; float32 authored values)
    L0 = layouts[(base_cfg, base_scene)]
    d0 = torch.minimum((L0 - pins0[0]).abs(), (torch.cat([L0[:, :3], -L0[:, 3:]], 1) - pins0[0]).abs()).max()
    assert float(d0) < 1e-5, (f"layout formula vs authored scene: max diff {float(d0):.2e}\nformula {L0.tolist()}\n"
                              f"authored {pins0[0].tolist()}")
    print(f"[sg] {len(layouts)} scene layouts, one physics set-up (authored {base_cfg} scene {base_scene}; formula "
          f"check {float(d0):.1e})", flush=True)
    lay = pins0.clone()                                  # per env: the layout its current job starts from
    ctrl = BatchedCIC(n, dt=dt)                         # controller at the physics rate (update_rate = physics Hz)
    off, tz = a0.pusher_offset, a0.table_z
    Kt = torch.tensor(K_fix, dtype=torch.float64).repeat(n, 1)
    Dt = torch.tensor(D_fix, dtype=torch.float64).repeat(n, 1)
    pool = C3Pool(args.workers or n)

    # ---- slot state
    cur = [None] * n                                    # current Job per slot
    qi = [0] * n                                        # next queue index
    settle_left = np.zeros(n, int)                      # ticks left in the post-reset home settle
    park = np.zeros(n, int)                             # --reset-park: 1 parked, 2 parked through >= 1 physics tick
    done_all = [False] * n
    tm = dict(physics=0.0, control=0.0, state=0.0, episode=0.0, plan=0.0, goal=0.0, reset=0.0, io=0.0)
    n_plan_calls, n_plans, n_ticks = 0, 0, 0
    prof = None
    if args.profile:
        import cProfile
        prof = cProfile.Profile()
    ph_acc, ph_n = {}, {}                               # Episode.step() wall per phase at call time
    pause_log = []                                      # per tick with plans: (t, pause, n, max solve, median, busiest worker)

    def start_jobs(env_ids):
        """per-env reset to the scene layout + controller re-activation + a new Job / planner."""
        if not env_ids:
            return
        t0 = time.time()
        e_ = torch.as_tensor(env_ids)
        m = len(env_ids)
        for e in env_ids:                               # the layout of the job this env starts next
            sp_ = queues[e][qi[e]]
            lay[e] = layouts[(sp_["config"], sp_["scene"])]
        sc.set_arm_state(e_, qh[e_], torch.zeros(m, sc.D, dtype=torch.float64))
        if args.reset_park:                             # park first; the layout is written on the next tick
            pk = lay[e_].clone()
            pk[..., 2] += 2.0
            sc.set_pins(e_, pk, torch.zeros(m, P_, 6, dtype=torch.float64))
            park[e_.numpy()] = 1
        else:
            sc.set_pins(e_, lay[e_], torch.zeros(m, P_, 6, dtype=torch.float64))
        qa = torch.zeros(n, 7, dtype=torch.float64)
        qa[e_] = qh[e_, :7]
        ctrl.activate(e_, qa, torch.zeros(n, 7, dtype=torch.float64))
        inits = {}
        for e in env_ids:
            spec = queues[e][qi[e]]
            qi[e] += 1
            cur[e] = Job(spec, Rs[jk(spec)], kinds, masses, dt, out, digest)
            inits[e] = cur[e].init_args
            settle_left[e] = int(round(args.settle / dt))
        pool.call("sg_init", inits)
        pool.call("gs_init", {e: (cur[e].gs_args, cur[e].a.object if cur[e].a.declutter_shape else None)
                              for e in env_ids})
        ap = {e: (cur[e].ap_args,) for e in env_ids if cur[e].ap_args is not None}
        if ap:
            pool.call("ap_init", {e: v[0] for e, v in ap.items()})
        tm["reset"] += time.time() - t0

    def states():
        """per-env SimState from one batched read (pins, arm FK through the controller's model)."""
        q, dq = sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu()
        mo = ctrl.model.compute(q.numpy(), dq.numpy())
        _, _, J, pos, R = mo
        z = R[:, :, 2]
        p = pos + z * off
        dqn = dq.numpy()
        w = np.einsum("nij,nj->ni", J[:, 3:], dqn)
        v = np.einsum("nij,nj->ni", J[:, :3], dqn) + np.cross(w, z * off)
        pp = p - np.array([0.0, 0.0, tz])
        T = sc.pin_poses().cpu().double().numpy()           # x y z qx qy qz qw
        V = sc.pin_vels().cpu().double().numpy()            # lin, ang
        quat = np.concatenate([T[..., 6:7], T[..., 3:6]], -1)
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        return (q, dq, mo), [SE.SimState(t_sim, T[e, :, :3], quat[e], V[e, :, :3], V[e, :, 3:], pp[e], v[e],
                                         hand_yaw=float(yaw[e]), q=q[e].numpy().copy()) for e in range(n)], T, pp

    t_sim = 0.0
    start_jobs(list(range(n)))
    t_wall = time.time()
    last_print = t_wall
    cmd_p = np.zeros((n, 3))
    cmd_q = np.zeros((n, 4))
    cmd_tw = np.zeros((n, 6))
    cmd_wr = np.zeros((n, 6))
    cmd_int = np.zeros(n)
    have_cmd = np.zeros(n, bool)
    while not all(done_all):
        if (park == 2).any():                           # --reset-park: second half, after a stepped parked tick
            ep_ = torch.as_tensor(np.flatnonzero(park == 2))
            sc.set_pins(ep_, lay[ep_], torch.zeros(len(ep_), P_, 6, dtype=torch.float64))
            park[park == 2] = 0
        t0 = time.time()
        (q, dq, mo), S, T, pp = states()
        tm["state"] += time.time() - t0
        # ---- episodes
        t0 = time.time()
        outs, pend = {}, {}
        for e in range(n):
            j = cur[e]
            if j is None:
                continue
            if settle_left[e] > 0:
                settle_left[e] -= 1
                if settle_left[e] == 0:
                    j.ep.reset(S[e])
                    j.t_start = t_sim
                continue
            if j.ep.done or t_sim - j.t_start >= j.budget:
                continue
            ph_ = j.ep.phase
            if j.diag is not None and j.dg["plan"] is not None and ph_ == "exec":
                # as push_c3plus diag: pusher velocity over the last executed interval (knot K-1 .. K), before the stop
                tau_ = S[e].t - j.dg["t0"]
                if j.dg["nk"] <= j.cfg_e.K and tau_ >= float(j.dg["plan"].t_rel[j.dg["nk"]]) - 1e-9:
                    j.dg["nk"] += 1
                if j.dg["nk"] == j.cfg_e.K - 1:
                    j.dg["pre_v"] = np.array(S[e].pusher_vel, dtype=float).copy()
            tp_ = time.perf_counter()
            if prof is not None:
                prof.enable()
            outs[e] = j.ep.step(S[e])
            if prof is not None:
                prof.disable()
            ph_acc[ph_] = ph_acc.get(ph_, 0.0) + time.perf_counter() - tp_
            ph_n[ph_] = ph_n.get(ph_, 0) + 1
            j.traj.append((t_sim, T[e], pp[e]))
        tm["episode"] += time.time() - t0
        # ---- answer requests (lockstep: physics waits); requests may chain
        t_pause0, tick_solves, tick_worker = time.time(), [], {}
        while True:
            goals = [e for e, o in outs.items() if o.freeze and o.goal_request is not None]
            plans = [e for e, o in outs.items() if o.freeze and o.plan_request is not None]
            appr = [e for e, o in outs.items() if o.freeze and getattr(o, "approach_request", None) is not None]
            if not goals and not plans and not appr:
                break
            if appr:
                t0 = time.time()
                ares = pool.call("ap_plan", {e: (outs[e].approach_request,) for e in appr})
                for e in appr:
                    st_, psi_, inf_ = ares[e]
                    cur[e].logs["approach"].append(dict(t=t_sim, attempt_id=outs[e].approach_request.attempt_id,
                                                        start=json.dumps(np.asarray(st_).tolist()), hand_yaw=psi_,
                                                        info=json.dumps(inf_, default=float)))
                    outs[e] = cur[e].ep.set_approach(st_, psi_)
                tm["approach"] = tm.get("approach", 0.0) + time.time() - t0
            t0 = time.time()
            gres = pool.call("gs_next", {e: (outs[e].goal_request.state,) for e in goals}) if goals else {}
            for e in goals:
                j = cur[e]
                g, why = gres[e]
                j.logs["goals"].append(dict(t=t_sim, attempt_idx=outs[e].goal_request.attempt_idx,
                                            target=None if g is None else g[0],
                                            goal=None if g is None else json.dumps(np.asarray(g[1]).tolist()),
                                            why=json.dumps(why, default=float)))
                outs[e] = j.ep.set_goal(*(g if g is not None else (None,)))
            tm["goal"] += time.time() - t0
            if plans:
                t0 = time.time()
                res = pool.call({e: "sg_plan" if cur[e].diag is None else "sg_plan_snap" for e in plans},
                                {e: (outs[e].plan_request,) for e in plans})
                tm["plan"] += time.time() - t0
                n_plan_calls += 1
                n_plans += len(plans)
                for e in plans:
                    tick_solves.append(pool.wall[e])
                    w_ = pool.worker_of(e)
                    tick_worker[w_] = tick_worker.get(w_, 0.0) + pool.wall[e]
                for e in plans:
                    pl = res[e]
                    if cur[e].diag is not None:
                        import pickle
                        pl, snap_ = res[e]
                        rq_ = outs[e].plan_request
                        cur[e].diag.append(dict(req=rq_, pre_v=cur[e].dg["pre_v"], plan=pl, state=pickle.loads(snap_)))
                        cur[e].dg.update(plan=pl, t0=rq_.state.t, nk=0, pre_v=None)
                    pl.solve.update(cpu_model=platform.processor() or "", node=platform.node(), cpu_load1=os.getloadavg()[0])
                    cur[e].n_plans += 1
                    outs[e] = cur[e].ep.set_plan(pl)
        if tick_solves:
            pause_log.append((t_sim, time.time() - t_pause0, len(tick_solves), max(tick_solves),
                              float(np.median(tick_solves)), max(tick_worker.values())))
        # ---- events, logs, commands
        t0 = time.time()
        reps = {}
        for e, o in outs.items():
            for ev in o.events:
                if ev["event"] == "attempt_end":
                    reps.setdefault(e, []).append((ev["target"], ev["goal"], ev["status"] == "success"))
        while reps:                                     # in event order per env (at most one per env per round)
            pool.call("gs_report", {e: r.pop(0) for e, r in reps.items()})
            reps = {e: r for e, r in reps.items() if r}
        for e, o in outs.items():
            j = cur[e]
            for k, v in j.ep.drain_logs().items():
                j.logs[k] += v
            c = o.command
            if c is None:
                continue
            Rd = R_yaw(c.yaw)
            cmd_p[e] = c.p + [0.0, 0.0, tz] - Rd[:, 2] * off
            cmd_q[e] = mat_to_quat(Rd)
            cmd_tw[e, :3], cmd_tw[e, 3:] = c.v, 0.0
            cmd_wr[e, :3], cmd_wr[e, 3:] = (c.ff if np.any(c.ff) else 0.0), 0.0
            cmd_int[e] = float(bool(c.integral))
            have_cmd[e] = True
        newm = torch.zeros(n, dtype=torch.bool)
        for e in outs:
            newm[e] = bool(have_cmd[e])
        if bool(newm.any()):
            tt = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
            ctrl.command(newm, pose_p=tt(cmd_p), pose_q_xyzw=tt(cmd_q), twist=tt(cmd_tw), wrench=tt(cmd_wr),
                         stiffness=Kt, damping=Dt, integral=tt(cmd_int))
        # finished jobs: write, then next job in the slot (per-env reset) or idle
        nxt = []
        for e in range(n):
            j = cur[e]
            if j is None or settle_left[e] > 0 or j.t_start is None:
                continue
            if j.ep.done or t_sim - j.t_start >= j.budget:
                for k, v in j.ep.drain_logs().items():
                    j.logs[k] += v
                j.write(dict(t_end=t_sim, budget_hit=not j.ep.done))
                att = j.logs["attempts"]
                print(f"[sg] slot {e} job {j.spec['job']} (seed {j.spec['seed']}, order {j.spec['order']}) done at sim "
                      f"{t_sim:.1f} s: {sum(bool(r['success']) for r in att)}/{len(att)} goals, {j.n_plans} plans", flush=True)
                cur[e] = None
                if qi[e] < len(queues[e]):
                    nxt.append(e)
                else:
                    done_all[e] = True
        tm["io"] += time.time() - t0
        start_jobs(nxt)
        if nxt:                                         # reset envs: the controller must see the written state
            q, dq = sc.q()[:, :7].double().cpu(), sc.dq()[:, :7].double().cpu()
            mo = ctrl.model.compute(q.numpy(), dq.numpy())
        # ---- physics: one controller update + one physics step with the tick's command (plain lockstep)
        t0 = time.time()
        tc = time.time()
        tau = ctrl.step(q, dq, new_cmd_mask=newm, model_out=mo)
        tm["control"] += time.time() - tc
        sc.set_effort(tau)
        sim.step(render=False)
        t_sim += dt
        tm["physics"] += time.time() - t0
        park[park == 1] = 2
        n_ticks += 1
        if time.time() - last_print > 60:
            last_print = time.time()
            el = time.time() - t_wall
            print(f"[sg] sim {t_sim:.1f} s, wall {el:.0f} s ({t_sim / el:.3f} sim s / wall s per env), plans {n_plans} "
                  f"in {n_plan_calls} lockstep calls; " + ", ".join(f"{k} {v:.0f}" for k, v in tm.items()), flush=True)
    wall = time.time() - t_wall
    tm_ = dict(tm, physics_net=tm["physics"] - tm["control"])
    PL = np.array(pause_log) if pause_log else np.zeros((0, 6))
    np.savez_compressed(os.path.join(out, "pauses.npz"), pauses=PL,
                        cols=np.array(["t_sim", "pause_s", "n_plans", "max_solve_s", "median_solve_s", "busiest_worker_s"]))
    pause = dict(n_ticks_paused=len(PL), share_of_ticks=len(PL) / max(1, n_ticks),
                 pause_s_median=float(np.median(PL[:, 1])) if len(PL) else None,
                 pause_s_p95=float(np.percentile(PL[:, 1], 95)) if len(PL) else None,
                 pause_s_total=float(PL[:, 1].sum()) if len(PL) else 0.0,
                 plans_per_paused_tick=float(PL[:, 2].mean()) if len(PL) else None,
                 straggler_share=float(PL[:, 3].sum() / max(1e-9, PL[:, 1].sum())) if len(PL) else None,
                 busiest_worker_share=float(PL[:, 5].sum() / max(1e-9, PL[:, 1].sum())) if len(PL) else None,
                 median_solve_s=float(np.median(PL[:, 4])) if len(PL) else None)
    json.dump(dict(n=n, sim_s=t_sim, wall_s=wall, sim_per_wall_per_env=t_sim / wall, aggregate=n * t_sim / wall,
                   n_ticks=n_ticks, n_plans=n_plans, n_plan_calls=n_plan_calls, plans_per_call=n_plans / max(1, n_plan_calls),
                   timing_s=tm_, pause=pause,
                   step_by_phase={k: dict(calls=ph_n[k], total_s=v, us_per_call=1e6 * v / ph_n[k]) for k, v in ph_acc.items()}, workers=args.workers or n, manifest=digest, config=args.config, scene=args.scene, node=platform.node()),
              open(os.path.join(out, "timing.json"), "w"), indent=1)
    print(f"[sg] done: {t_sim:.1f} sim s x {n} envs in {wall:.0f} s wall ({n * t_sim / wall:.2f}x aggregate); "
          + ", ".join(f"{k} {v:.0f} s" for k, v in tm_.items()), flush=True)
    if prof is not None:
        prof.dump_stats(os.path.join(out, "episode.prof"))
    pool.close()
    app.close()


if __name__ == "__main__":
    main()
