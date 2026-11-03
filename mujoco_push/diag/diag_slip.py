"""Per-replan comparison of planned vs actual pusher slip along the T face, and planned vs real friction use."""
import sys, pickle; sys.path.insert(0, '.')
import numpy as np, mujoco
import controller as C
from lcs import ObjectGeometry, quat_to_mat, IPE, IPO, IQ
from scene import make_object

seed, out = int(sys.argv[1]), sys.argv[2]
extra = sys.argv[3:]
plans, forces = [], []
orig_step = C.SamplingC3.step
def step(self, x, t):
    cmd = orig_step(self, x, t)
    if cmd.mode == "c3":
        pl = cmd.info["plan"]
        plans.append(dict(t=t, x0=pl["X"][0].copy(), x1=pl["X"][1].copy(), lam0=pl["Lam"][0][:4].copy(), lamall=pl["Lam"][0].copy(), xmeas=x.copy()))
    return cmd
C.SamplingC3.step = step
_mj_step = mujoco.mj_step
state = {}
def mj_step(m, d):
    _mj_step(m, d)
    if "tip" not in state:
        state["tip"] = m.geom("pusher_tip").id
        state["obj"] = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "object"}
    if int(round(d.time * 1000)) % 5: return
    fn = ft = 0.0
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if {c.geom1, c.geom2} & {state["tip"]} and ({c.geom1, c.geom2} & state["obj"]):
            mujoco.mj_contactForce(m, d, i, f6)
            fn += f6[0]; ft += np.hypot(f6[1], f6[2])
    forces.append((d.time, fn, ft))
mujoco.mj_step = mj_step
sys.argv = ["run.py", "--goals", "3", "--seed", str(seed), "--trace", "--quiet", "--out", out] + (extra or ["--object", "T"])
import run; run.main()
pickle.dump(dict(plans=plans, forces=np.array(forces)), open(f"{out}/slip.pkl", "wb"))
