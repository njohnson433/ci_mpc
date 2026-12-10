"""vec_env: the pipeline's run configuration for (config, scene, seed), taken from the pipeline's own code.

c3plus_batch.py builds the runner command (COMMON + CONFIGS[config] + seed_extra args, env = ENV + CONFIG_ENV + scene
env) and push_c3plus.main() turns it into its namespace `a`, the planner cfg dict and z_push. Rather than re-implement
that, run_config() executes push_c3plus.main() with that command line up to the point where it creates its planner
process (nothing before it touches ROS / Isaac; it only makes the --out dir) and captures (a, cfg) there.
The batch passes ONE --seed (= scene index = planner / episode seed); here scene and seed are separate arguments.
"""
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ISAAC = os.path.join(os.path.dirname(HERE), "isaac")


class _Captured(Exception):
    pass


def run_config(config, scene, seed=None):
    """-> dict(a=Namespace, cfg=planner cfg, env=PUSH_* env, argv=list). seed None = scene (as the batch)."""
    seed = scene if seed is None else seed
    sys.path.insert(0, ISAAC)
    import c3plus_batch as CB
    import push_c3plus as P
    xargs, xenv = CB.seed_extra(config, scene)
    common = CB.COMMON[2:] if xargs else CB.COMMON
    env = {**CB.ENV, **CB.CONFIG_ENV.get(config, {}), **xenv}
    tmp = tempfile.mkdtemp(prefix="vec_cfg_")
    argv = ["push_c3plus.py", "--sync-dir", tmp, "--out", os.path.join(tmp, "out"), "--seed", str(seed), *common,
            *CB.CONFIGS[config], *xargs]
    held = {}
    orig_parse = argparse.ArgumentParser.parse_args

    def parse(self, *a_, **k_):
        ns = orig_parse(self, *a_, **k_)
        held.setdefault("a", ns)
        return ns

    class _CF:
        @staticmethod
        def ProcessPoolExecutor(*_a, initargs=(), **_k):
            held["cfg"] = initargs[0]
            raise _Captured()

    old_env = {k: os.environ.get(k) for k in env}
    old_argv, old_cf = sys.argv, P.cf
    os.environ.update({k: str(v) for k, v in env.items()})
    sys.argv, P.cf = argv, _CF
    argparse.ArgumentParser.parse_args = parse
    try:
        P.main()
    except _Captured:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig_parse
        sys.argv, P.cf = old_argv, old_cf
    # keep env vars the planner side reads at run time (DECLUTTER_REACH_MAP); restore the rest
    for k, v in old_env.items():
        if k == "DECLUTTER_REACH_MAP":
            continue
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    assert "cfg" in held, "push_c3plus.main() did not reach the planner pool"
    return dict(a=held["a"], cfg=held["cfg"], env=env, argv=argv[1:])


if __name__ == "__main__":
    r = run_config(sys.argv[1] if len(sys.argv) > 1 else "PDS1p", int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    a = r["a"]
    print("stop_and_go", a.stop_and_go, "seed", a.seed, "declutter", a.declutter, "sg_k", a.sg_k, "timeout", a.timeout)
    print("cfg", {k: v for k, v in r["cfg"].items() if k != "over"})
    print("over", r["cfg"]["over"])
    print("env", {k: v for k, v in r["env"].items() if k.startswith(("PUSH", "DECL", "CONTROLLER"))})
