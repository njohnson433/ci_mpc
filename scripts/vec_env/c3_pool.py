"""vec_env: one persistent C3+ planner process per environment, driven in lockstep.

Each worker owns exactly one planner (push_c3plus's w_init / w_reset_goal / w_set_progress / w_cycle, imported, not
copied: the worker module IS scripts/isaac/push_c3plus.py on this branch). A worker's output depends only on the
sequence of calls it received since its last (re)init, never on wall time or on other workers:
  - BLAS / OpenMP threads = 1 in every worker (set before numpy is imported in the spawned process),
  - the planner's own RNG is seeded from cfg["seed"] at (re)init (SamplingC3: np.random.default_rng(cp.seed)),
  - cp.eval_workers forced to 0 by default (no nested pool; the envs are the parallelism), see test_c3_det.py,
  - the solve-time filter is fed only what the caller passes as last_solve (stop-and-go: a seeded draw, not wall time).

Lockstep: call(fn, {env: args}) sends to all named envs, then waits for all of them; results come back keyed by env.
Wall time of a worker never reaches the simulation (the caller advances the episode clock by its own rule).

Usage
    pool = C3Pool(n_workers=16)
    pool.init({e: cfg_e for e in envs})                 # (re)create the planner of each env (per-env reset)
    pool.call("w_reset_goal", {e: (goal_xy, yaw) ...})
    out = pool.call("w_cycle", {e: (x, t, last_solve, x_gt, clutter) ...})   # {e: dict}
    pool.close()
"""
import multiprocessing as mp
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ISAAC = os.path.join(os.path.dirname(HERE), "isaac")

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")


def _worker(conn, wid, threads, cpu):
    for k in _THREAD_VARS:                      # before numpy: spawned process, nothing imported yet
        os.environ[k] = str(threads)
    os.environ["OPENBLAS_CORETYPE"] = "Haswell"  # same OpenBLAS kernels on every machine (Euler AMD: AVX-512 otherwise)
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    sys.path.insert(0, ISAAC)
    import push_c3plus as P                     # noqa: E402  (worker functions + module-level _C planner state)
    fns = {n: getattr(P, n) for n in ("w_init", "w_reset_goal", "w_set_progress", "w_cycle", "w_sg_init", "w_sg_plan")}
    from ci_mpc_planner import s1_planner as SP
    planners = {}                               # env -> s1_planner.C3Planner (several envs per worker, kept apart)
    goal_setters = {}                           # env -> s1_planner.PlanPushGoalSetter
    approaches = {}                             # env -> s1_planner.RobotApproach (first_contact "runner")
    conn.send(("ready", os.getpid()))
    while True:
        msg = conn.recv()
        if msg is None:
            break
        name, env, args = msg
        t0 = time.perf_counter()
        try:
            if name == "sg_init":               # per-env reset: a brand-new planner object for this env
                cfg, kinds, masses, art_args = args
                planners[env] = SP.C3Planner(cfg, kinds=kinds, masses=masses, art_args=art_args)
                out = None
            elif name == "sg_plan":
                out = planners[env].plan(*args)
            elif name == "sg_plan_snap":        # planner-call logging (push_c3plus --sg-diag): the planner state BEFORE
                import pickle                   # the call, serialized before plan() runs (no later in-place edits)
                s_ = pickle.dumps(planners[env].snapshot())
                out = (planners[env].plan(*args), s_)
            elif name == "gs_init":             # s1_planner.PlanPushGoalSetter per env (its own avoid list)
                # declutter footprint: module-level in declutter, set as push_c3plus main does (--declutter-shape:
                # set_shape_object(--object), else the pin). One object type per launch (sg_vec asserts it).
                from ci_mpc_planner import declutter as DC
                shape = args[1] if len(args) > 1 else None
                if shape:
                    DC.set_shape_object(shape)
                else:
                    DC.set_shape(None)
                goal_setters[env] = SP.PlanPushGoalSetter(**args[0])
                out = None
            elif name == "gs_next":             # GoalRequest state -> ((target, goal) | None, why)
                g = goal_setters[env].next_goal(*args)
                out = (g, goal_setters[env].last_why)
            elif name == "gs_report":
                out = goal_setters[env].report(*args)
            elif name == "ap_init":             # s1_planner.RobotApproach per env (args, kwargs as push_c3plus)
                approaches[env] = SP.RobotApproach(*args[0], **args[1])
                out = None
            elif name == "ap_plan":             # ApproachRequest -> (start_xy, hand_yaw, info)
                out = approaches[env].plan(*args)
            else:                               # push_c3plus worker functions: module state, ONE env per worker
                if name in ("w_init", "w_sg_init"):
                    P._C.clear()
                out = fns[name](*args)
            conn.send(("ok", out, time.perf_counter() - t0))
        except Exception:
            conn.send(("err", traceback.format_exc(), time.perf_counter() - t0))


class C3Pool:
    def __init__(self, n_workers, threads=1, pin_cpus=None, force_serial_eval=True):
        """pin_cpus: list of CPU ids (worker i -> pin_cpus[i % len]); None = no affinity.
        force_serial_eval: cfg["over"]["cp"]["eval_workers"] = 0 in init() (one process per env)."""
        ctx = mp.get_context("spawn")
        os.environ["OPENBLAS_CORETYPE"] = "Haswell"   # inherited by the workers (also set again inside _worker)
        self.n, self.force_serial_eval = n_workers, force_serial_eval
        self.conns, self.procs = [], []
        # spawn re-imports the caller's __main__ script in every child: an Isaac Lab script would start a whole Kit
        # app per worker (1.9 GB RSS each). Hide the main file while starting the workers (they need nothing from it).
        main = sys.modules.get("__main__")
        mf = getattr(main, "__file__", None)
        if mf is not None:
            del main.__file__
        try:
            for i in range(n_workers):
                a, b = ctx.Pipe()
                cpu = None if pin_cpus is None else pin_cpus[i % len(pin_cpus)]
                # non-daemon: the planner may start its own eval pool
                p = ctx.Process(target=_worker, args=(b, i, threads, cpu), daemon=False)
                p.start()
                self.conns.append(a)
                self.procs.append(p)
        finally:
            if mf is not None:
                main.__file__ = mf
        self.pids = [c.recv()[1] for c in self.conns]
        self.wall = {}                          # last call's worker wall time per env [s] (diagnostics only)

    def init(self, cfgs):
        """{env: cfg} -> (re)create those envs' planners. Returns {env: None}."""
        out = {}
        for e, cfg in cfgs.items():
            if self.force_serial_eval:
                cfg = dict(cfg, over={**cfg["over"], "cp": {**cfg["over"]["cp"], "eval_workers": 0}})
            out[e] = cfg
        return self.call("w_init", {e: (c,) for e, c in out.items()})

    def worker_of(self, e):
        return e % self.n

    def call(self, name, args_by_env):
        """lockstep: send to every env's worker, then collect (a worker serves its envs in send order). name: one
        function name, or {env: name}."""
        for e, args in args_by_env.items():
            self.conns[self.worker_of(e)].send((name[e] if isinstance(name, dict) else name, e, tuple(args)))
        out = {}
        errs = []
        for e in args_by_env:
            st, val, w = self.conns[self.worker_of(e)].recv()
            self.wall[e] = w
            if st == "err":
                errs.append(f"env {e}: {val}")
            out[e] = val
        if errs:
            raise RuntimeError("C3Pool worker error(s):\n" + "\n".join(errs))
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
