"""vec_env: fixed, recorded assignment of jobs (scene, seed, config) to env slots.

GPU PhysX results depend on the env slot (T4: same inputs, different slot -> can diverge after chaotic contact) and,
after a partial reset, on the slot's history (test_reset.py: a reset leaves a 1e-10..1e-9 rad trace of the previous
episode). A job's result is therefore reproducible only given (n_envs, slot, position in the slot's queue, every
earlier job in that slot). This module makes that assignment a pure function of the job list and writes it out:

    plan = assign(jobs, n_envs)          # jobs: list of dicts with at least scene, seed, config
    write_manifest(path, plan, extra)    # JSON next to the results; replay a job exactly = rerun its whole slot queue

Rule: jobs sorted by (config, scene, seed) (canonical, independent of the caller's order), then dealt round-robin over
the slots: slot = i % n_envs, order = i // n_envs. Slot queues run back to back (a slot starts its next job as soon as
its current one ends: per-env reset); a slot never runs a job not listed for it.
"""
import hashlib
import json


def _key(j):
    return (str(j["config"]), str(j["scene"]), int(j["seed"]))


def assign(jobs, n_envs):
    js = sorted(jobs, key=_key)
    keys = [_key(j) for j in js]
    assert len(set(keys)) == len(keys), "duplicate (config, scene, seed) jobs"
    plan = []
    for i, j in enumerate(js):
        plan.append(dict(j, slot=i % n_envs, order=i // n_envs, job=i))
    return plan


def queues(plan, n_envs):
    q = [[] for _ in range(n_envs)]
    for p in sorted(plan, key=lambda p: (p["slot"], p["order"])):
        q[p["slot"]].append(p)
    return q


def digest(plan):
    s = json.dumps([[p["slot"], p["order"], *_key(p)] for p in plan], sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def write_manifest(path, plan, n_envs, extra=None):
    json.dump(dict(n_envs=n_envs, digest=digest(plan), rule="sorted (config, scene, seed); slot = i % n, order = i // n",
                   jobs=plan, **(extra or {})), open(path, "w"), indent=1)


def spread_plan(scene, seed, config, n_envs):
    """Slot-spread measurement (decision 3): the SAME job in every slot, order 0 (fresh slots)."""
    return [dict(scene=scene, seed=seed, config=config, slot=s, order=0, job=s) for s in range(n_envs)]


if __name__ == "__main__":
    jobs = [dict(scene=s, seed=sd, config=c) for c in ("A", "B") for s in range(5) for sd in (0, 1)]
    p1 = assign(jobs, 16)
    p2 = assign(list(reversed(jobs)), 16)
    assert digest(p1) == digest(p2)
    print(digest(p1), [(p["slot"], p["order"]) for p in p1[:20]])
