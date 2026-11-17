"""cube_tracker pieces without ROS: pusher_contact geometry and the BoxFilter."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci_mpc_perception.cube_tracker import BoxFilter, pusher_contact  # noqa: E402

ok = True


def check(name, cond, msg):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name}: {msg}")


# pusher 5 mm inside the -y face of a 50 mm box at the origin (yaw 0): shift +y... no: the box moves AWAY from the pusher
g, sh = pusher_contact((0.0, 0.0), 0.0, (0.05, 0.05), (0.0, -0.025 - 0.0088 + 0.005), 0.0088)
check("overlap", abs(g + 0.005) < 1e-9 and np.allclose(sh, [0.0, 0.005]), f"gap {g * 1e3:.1f} mm, shift {np.round(sh * 1e3, 2)} mm")
# rotated box (30 deg), pusher 10 mm outside its +x face: gap +10 mm, no shift
a = math.radians(30)
p = np.array([math.cos(a), math.sin(a)]) * (0.025 + 0.0088 + 0.010)
g, sh = pusher_contact((0.0, 0.0), a, (0.05, 0.05), p, 0.0088)
check("clear", abs(g - 0.010) < 1e-9 and not sh.any(), f"gap {g * 1e3:.1f} mm")
# filter: box moving at 20 mm/s in x, measured at 15 Hz with 2 mm noise -> position within 3 mm, velocity within 6 mm/s
rng = np.random.default_rng(0)
kf = BoxFilter(0.0, (0.0, 0.0), 0.0)
R = np.diag([0.002 ** 2, 0.002 ** 2, 0.05 ** 2])
for k in range(1, 46):
    t = k / 15
    kf.predict(t)
    kf.update(np.array([0.02 * t + rng.normal(0, 0.002), rng.normal(0, 0.002), 0.0]), R)
e = abs(kf.x[0] - 0.02 * 3.0)
check("filter", e < 0.003 and abs(kf.x[3] - 0.02) < 0.006, f"pos err {e * 1e3:.1f} mm, vx {kf.x[3] * 1e3:.1f} mm/s")
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
