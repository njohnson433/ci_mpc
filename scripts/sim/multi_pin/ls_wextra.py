"""limit_surface C3+ on the 11-19 two-pin case: neighbour 'stay' weight sweep (one lever). Prints the pin's own
xy weight for reference. Run: python3 scripts/sim/multi_pin/ls_wextra.py [model]"""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
model = sys.argv[1] if len(sys.argv) > 1 else "ls"
sys.argv = sys.argv[:1]
exec(open('fl_plan.py').read().split('if __name__')[0])
c, x, xg, Q, Rm, L = model_problem(1, model)
print(f"pin xy weight Q {Q[7,7]:.0f}; neighbour xy weight Q {Q[NX+4,NX+4]:.0f} (w_extra {c.cp.w_extra})")
for wx in (1.0, 10.0, 25.0, 100.0):
    for admm in (3, 8, 16):
        cp0 = c.cp.w_extra
        import ci_mpc_planner.c3plus.controller as C
        orig = C.SamplingC3._costs
        def patched(self, x_, xg_, wx=wx):
            self.cp.w_extra = wx
            return orig(self, x_, xg_)
        C.SamplingC3._costs = patched
        r = run(1, model, admm)
        C.SamplingC3._costs = orig
        print(f"w_extra {wx:5.0f} admm {admm:2d} | viol {r['viol']:6.2f} | qp bad {r['qpbad']}/{r['nq']} | plan pin {r['plan']:+6.1f}, nb "
              f"{r['nb']:5.2f} | TRUE pin {r['true']:+6.1f} nb {r['nb_true']:.2f} | COULOMB pin {r['true_c']:+6.1f} nb {r['nb_true_c']:.2f} | "
              f"{r['ms']:.0f} ms", flush=True)
