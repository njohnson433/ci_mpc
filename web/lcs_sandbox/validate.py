#!/usr/bin/env python3
"""Check the browser port (web/lcs_sandbox/lcs_core.js) against ci_mpc_planner/lcs_toy.py.

    ~/ci_mpc_viz_venv/bin/python web/lcs_sandbox/validate.py

Compares: LCS matrices at random states, an 80-step plant trajectory under a fixed input, the first C3 solve at
three states, and closed-loop runs (the lesson experiments) on final cube x error.
"""
import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.lcs_toy import C3, C3Config, CostConfig, Params, Plant, Push1D, Sandbox, build_lcs  # noqa: E402

NODE = r"""
const L = require(process.argv[1]);
const spec = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = {lcs: [], plant: null, c3: [], loops: []};
const p = Object.assign({}, L.DEFAULTS.params);
for (const x of spec.states) { const l = L.buildLCS(L.Push1D, x, p); out.lcs.push({A:l.A,B:l.B,D:l.D,d:l.d,E:l.E,F:l.F,H:l.H,c:l.c}); }
let x = spec.plant.x0; const traj = [];
for (const u of spec.plant.u) { x = L.plantStep(L.Push1D, x, [u], p).x; traj.push(x); }
out.plant = traj;
for (const x of spec.states) { const l = L.buildLCS(L.Push1D, x, p); const r = L.c3Solve(l, x, L.Push1D.cost(L.DEFAULTS.cost, p), L.DEFAULTS.c3); out.c3.push({u0: r.u0[0], viol: r.viol, ms: r.time*1000}); }
for (const lp of spec.loops) { const sb = new L.Sandbox(lp.opts); for (let k = 0; k < lp.steps; k++) sb.step(); out.loops.push(sb.summary()); }
process.stdout.write(JSON.stringify(out));
"""

LOOPS = [
    ("default", {}, {}),
    ("cost.q_x=100 (stall)", {"cost": {"q_x": 100.0}}, {"cost": CostConfig(q_x=100.0)}),
    ("c3.dual_rescale off", {"c3": {"dual_rescale": False}}, {"c3": C3Config(dual_rescale=False)}),
    ("m_cube 0.05, rho0 1", {"pModel": {"m_cube": 0.05}, "pPlant": {"m_cube": 0.05}, "c3": {"rho0": 1.0}},
     {"p_model": Params(m_cube=0.05), "p_plant": Params(m_cube=0.05), "c3": C3Config(rho0=1.0)}),
    ("m_cube 0.05, rho0 0.1", {"pModel": {"m_cube": 0.05}, "pPlant": {"m_cube": 0.05}},
     {"p_model": Params(m_cube=0.05), "p_plant": Params(m_cube=0.05)}),
    ("mu 0.1 (overshoot)", {"pModel": {"mu_table": 0.1}, "pPlant": {"mu_table": 0.1}},
     {"p_model": Params(mu_table=0.1), "p_plant": Params(mu_table=0.1)}),
    ("model mu 0.3 / plant 0.5", {"pModel": {"mu_table": 0.3}, "pPlant": {"mu_table": 0.5}},
     {"p_model": Params(mu_table=0.3), "p_plant": Params(mu_table=0.5)}),
]


def main():
    rng = np.random.default_rng(1)
    p = Params()
    states = []
    for _ in range(3):
        gap = rng.uniform(0.0, 0.02)
        xc = rng.uniform(-0.02, 0.05)
        states.append([xc, xc - p.w / 2 - gap, rng.uniform(-0.2, 0.2), rng.uniform(-0.3, 0.3)])
    u_seq = [float(3 * np.sin(0.1 * k) + 1.0) for k in range(80)]
    x0 = Push1D().x0(p).tolist()
    steps = 150
    spec = {"states": states, "plant": {"x0": x0, "u": u_seq},
            "loops": [{"opts": o, "steps": steps} for _, o, _ in LOOPS]}
    js = json.loads(subprocess.run(["node", "-e", NODE, os.path.join(HERE, "lcs_core.js")], input=json.dumps(spec),
                                   capture_output=True, text=True, check=True).stdout)
    model = Push1D()
    err = 0.0
    for s, jl in zip(states, js["lcs"]):
        L = build_lcs(model, np.array(s), p)
        for k in "ABDdEFHc":
            err = max(err, np.abs(np.array(jl[k]) - getattr(L, k)).max())
    print(f"LCS matrices, 3 states: max |diff| {err:.1e}  [{'PASS' if err < 1e-12 else 'FAIL'}]")
    plant = Plant(model, p)
    x = np.array(x0)
    perr = 0.0
    for u, xj in zip(u_seq, js["plant"]):
        x, _, _ = plant.step(x, np.array([u]))
        perr = max(perr, np.abs(x - np.array(xj)).max())
    print(f"plant, 80 steps: max |x diff| {perr:.1e}  [{'PASS' if perr < 1e-9 else 'FAIL'}]")
    for s, jc in zip(states, js["c3"]):
        L = build_lcs(model, np.array(s), p)
        u, info = C3(C3Config()).solve(L, np.array(s), model.cost(CostConfig(), p))
        print(f"C3 first solve at x={np.round(s, 3)}: u0 py {u[0]:+.4f} js {jc['u0']:+.4f} N; "
              f"viol py {info['viol']:.2g} js {jc['viol']:.2g}; js {jc['ms']:.0f} ms")
    print(f"closed loop, {steps} steps (3 s): final cube x error [mm]")
    for (name, _, pyk), jl in zip(LOOPS, js["loops"]):
        s = Sandbox(**pyk)
        for _ in range(steps):
            s.step()
        sp = s.summary()
        print(f"  {name:28s} py {sp['x_err_mm']:+8.2f}  js {jl['x_err_mm']:+8.2f}   viol med py {sp['viol_med']:.2g} "
              f"js {jl['viol_med']:.2g}   ms py {sp['solve_ms_med']:.1f} js {jl['solve_ms_med']:.1f}")


if __name__ == "__main__":
    main()
