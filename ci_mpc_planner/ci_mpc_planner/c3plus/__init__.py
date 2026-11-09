"""C3+ sampling-based contact-implicit MPC (port of DAIRLab Push Anything / c3 @5c08cb2 + dairlib push_anything_dev).

    objects     ObjectSpec / Part / make_object: planar objects made of box / cylinder parts
    lcs         PlannerParams, ObjectGeometry, LCSFactory: the pusher-object-table LCS (19 states)
    c3plus      C3Options, C3Plus: ADMM (QP -> complementarity projection -> rho_scale) solver
    controller  ControllerParams, SamplingC3: sampling controller (C3 / reposition modes, sample buffer)

Moved here from mujoco_push/ on 2026-11-09 (mujoco_push/{objects,lcs,c3plus,controller}.py are now aliases of these
modules, so the MuJoCo tools and scripts/isaac/push_c3plus.py keep working). Pure numpy / scipy / osqp: no ROS, no
simulator.
"""
