"""limit_surface (linear ellipsoidal-LS mobility, planning model) vs fixed_load (exact Coulomb table friction with
stiction, criterion-1 physics) on the same commanded pusher paths (2026-11-23). Same pusher kinematics, compare the
pin poses after 0.9 s: does the linear model reproduce the Coulomb outcome? Speeds 1 / 3 / 6 cm/s (v_nom 3 cm/s),
offsets 0 / 6 / 12 mm from the COM, push angle 0 / 30 deg off the face normal, plus the chain and a 2-pin oblique contact.
Run: python3 scripts/sim/multi_pin/ls_vs_fl.py"""
import os, sys
sys.argv = sys.argv[:1]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fl_physics.py')).read().split('def main')[0])

def final(gm, pins, tip, v, steps=12):
    f, g = factory(len(pins) - 1, ground_model=gm)
    o = rollout(f, state(g, pins, tip), v, steps)
    return o[-1]["bodies"], np.mean([s["fee"][0] for s in o[3:]])

f0, g = factory(0)
cx = g.com[0]; side = 0.0079
print(f"ellipsoidal LS of the pin: f_max {f0.ls_params(0, state(g, [(0.4 - cx, 0, 0)], (0, 0, 0)), np.array([0.4, 0, g.h]))}")
rows = []
for spd in (0.01, 0.03, 0.06):
    for off in (0.0, 0.006, 0.012):
        for ang in (0.0, 30.0):
            a = np.radians(ang); v = spd * np.array([np.sin(a), np.cos(a), 0.0])
            pins = [(0.4 - cx, 0.0, 0.0)]; tip = (0.4 + off, -side - 0.0005, 0.005)
            bf, ff = final("fixed_load", pins, tip, v); bl, fl_ = final("limit_surface", pins, tip, v)
            dp = 1e3 * np.hypot(bf[0][0] - bl[0][0], bf[0][1] - bl[0][1]); dy = np.degrees(bf[0][2] - bl[0][2])
            rows.append((dp, abs(dy)))
            print(f"v {spd*100:.0f} cm/s off {off*1e3:4.1f} mm ang {ang:4.1f}: Coulomb pin d({1e3*(bf[0][0]-0.4+cx):+5.1f},{1e3*bf[0][1]:+5.1f}) "
                  f"yaw {np.degrees(bf[0][2]):+6.1f} F {ff:.3f} | LS d({1e3*(bl[0][0]-0.4+cx):+5.1f},{1e3*bl[0][1]:+5.1f}) yaw "
                  f"{np.degrees(bl[0][2]):+6.1f} F {fl_:.3f} | diff {dp:4.1f} mm {dy:+5.1f} deg", flush=True)
for name, pins in (("chain gap 10", [(0.4 - cx, 0.0, 0.0), (0.4 - cx, 0.020, 0.0)]),
                   ("oblique nb (30 deg, 6 mm ahead-right)", [(0.4 - cx, 0.0, 0.0), (0.4 - cx + 0.012, 0.016, np.radians(30))]),
                   ("untouched nb 16 mm", [(0.4 - cx, 0.0, 0.0), (0.4 - cx + 0.055, 0.0, 0.0)])):
    bf, ff = final("fixed_load", pins, (0.4, -side - 0.0005, 0.005), (0, 0.03, 0), 16)
    bl, fl_ = final("limit_surface", pins, (0.4, -side - 0.0005, 0.005), (0, 0.03, 0), 16)
    print(f"{name}: " + " | ".join(f"body {b}: Coulomb ({1e3*bf[b][0]:.1f},{1e3*bf[b][1]:.1f},{np.degrees(bf[b][2]):+.1f}) LS "
                                     f"({1e3*bl[b][0]:.1f},{1e3*bl[b][1]:.1f},{np.degrees(bl[b][2]):+.1f})" for b in range(2))
          + f" | tip F {ff:.3f} / {fl_:.3f}")
r = np.array(rows)
print(f"single-pin sweep: pose diff median {np.median(r[:,0]):.1f} mm / {np.median(r[:,1]):.1f} deg, max {r[:,0].max():.1f} mm / {r[:,1].max():.1f} deg")
