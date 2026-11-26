"""AnDn = ||A|| / ||D|| (c3 LCS::ScaleComplementarityDynamics, Frobenius norms at knot 0) of DAIRLab's Push-T LCS vs the
T's model mass, on logged states (ci_mpc 2026-11-26). Reuses pa_replay's plant / contact setup."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pa_replay as R
from pydrake.autodiffutils import AutoDiffXd
from pyc3 import multibody as MB

cases = np.load(sys.argv[1])
plant, pctx, pad, pctx_ad = R.build()
gb = lambda body, i=0: plant.GetCollisionGeometriesForBody(plant.GetBodyByName(body))[i]  # noqa: E731
EE, GR = gb("end_effector_simple"), gb("ground")
groups = [[(EE, GR)], [(EE, gb("horizontal_link")), (EE, gb("vertical_link"))], [(gb("vertical_link", i), GR) for i in (1, 2, 3)]]
nu = plant.num_actuators()
out = []
for m in [0.01, 0.0226, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
    for name in ("vertical_link", "horizontal_link"):
        plant.GetBodyByName(name).SetMass(pctx, m / 2)
        pad.GetBodyByName(name).SetMass(pctx_ad, AutoDiffXd(m / 2))
    s, dn_obj, dn_ee = [], [], []
    for c in range(0, len(cases["t"]), 10):
        x0 = cases["X"][c][:, 0].astype(float)
        plant.SetPositionsAndVelocities(pctx, x0)
        plant.get_actuation_input_port().FixValue(pctx, 1000 * np.ones(nu))
        pairs = []
        for grp, n in zip(groups, [0, 1, 3]):
            if n:
                pairs += list(MB.LCSFactory.GetNClosestContactPairs(plant, pctx, grp, n))
        o = MB.LCSFactoryOptions()
        o.dt, o.N, o.contact_model = R.DT, R.N, "anitescu"
        o.num_contacts = 4
        o.num_friction_directions_per_contact = [2] * 4
        o.mu_per_contact = [0.42, 0.46, 0.46, 0.46]
        o.planar_normal_direction_per_contact = [[0.0, 0.0, 1.0]] * 4
        fac = MB.LCSFactory(plant, pctx, pad, pctx_ad, pairs, o)
        fac.UpdateStateAndInput(x0, 1000 * np.ones(nu))
        lcs = fac.GenerateLCS()
        A, D = np.array(lcs.A()[0]), np.array(lcs.D()[0])
        s.append(np.linalg.norm(A) / np.linalg.norm(D))
        dn_ee.append(np.linalg.norm(D[[0, 1, 2, 10, 11, 12]]))          # EE position / velocity rows
        dn_obj.append(np.linalg.norm(np.delete(D, [0, 1, 2, 10, 11, 12], axis=0)))
    out.append((m, float(np.median(s)), float(np.median(dn_ee)), float(np.median(dn_obj))))
    print(f"m {m:6.4f} kg: AnDn {np.median(s):.4e}  ||D|| EE rows {np.median(dn_ee):9.3f}  object rows {np.median(dn_obj):9.3f}  "
          f"-> physical slip / force penalty weight x 1/AnDn^2 = {1 / np.median(s) ** 2:.3e}", flush=True)
np.save(sys.argv[1].replace("cases.npz", "andn_vs_mass.npy"), np.array(out))
