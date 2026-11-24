"""Designed approach (problem 2, src-f1 2026-11-24): its parameters DERIVED from measured quantities, no hand-set values.

Inputs (all measured, see docs/PROGRESS.md 2026-11-23 / 11-24):
  tracker_near_xy  pin tracker xy noise per axis with the tip near the pin [m]   (tracker_model.json "near")
  tool_spread      tool-tip calibration spread [m]                                (tipcal "spread", e.g. 0.73 mm)
  mu_ground        pin-table friction coefficient                                 (0.46)
  restitution      impact coefficient e of the tip striking a still pin           (robot replay fit)
Derived:
  standoff_clear   tip surface -> any other pin at the standoff: 3 sigma of the in-plane position error of the pin
                   relative to the tip = 3 * sqrt(2 * tracker^2 + tool^2) (the descent must not touch a neighbour)
  standoff_dist    tip surface -> push face at the standoff: the same bound (the descent must not touch the pushed pin)
  approach_gap     'in contact' when the estimated gap is below the 1 sigma relative error
  approach_speed   contact is detected only at the next plan with fresh perception (t_detect = plan period + tracker
                   latency); until then the tip keeps going -> it may carry the pin at most 1 sigma:
                   v = min(sigma / t_detect, sqrt(2 mu g sigma) / (1 + e))   (the second term = impact launch bound;
                   2026-11-24 env: with only the launch bound, 57 mm/s carried pins ~11 mm before the handover)
  approach_cone    0: any face whose outward normal opposes the push direction (pushing on it moves the pin forward)
"""
import math

G = 9.81


def derive(tracker_near_xy: float, tool_spread: float, t_detect: float, mu_ground: float = 0.46,
           restitution: float = 1.0) -> dict:
    sigma = math.sqrt(2.0 * tracker_near_xy ** 2 + tool_spread ** 2)      # relative in-plane error (1 sigma)
    clear = 3.0 * sigma
    v = min(sigma / t_detect, math.sqrt(2.0 * mu_ground * G * sigma) / (1.0 + restitution))
    return dict(standoff_clear=clear, standoff_dist=clear, approach_gap=sigma, approach_speed=v, approach_cone=0.0)


def from_files(tracker_model_json: str, tool_spread: float, plan_period: float, mu_ground: float = 0.46,
               restitution: float = 1.0) -> dict:
    import json
    tm = json.load(open(tracker_model_json))
    return derive(1e-3 * tm["near"]["xy_std_mm"], tool_spread, plan_period + tm["latency_s"], mu_ground, restitution)


if __name__ == "__main__":
    import os
    p = from_files(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json"), 0.00073, 0.17)   # robot plan period
    print({k: round(v * 1e3, 2) if k != "approach_cone" else v for k, v in p.items()}, "(mm, mm/s for the speed)")
