"""Wrench model (user 2026-12-11): ONE model for planner and physics. The planner boxes are fitted to the mesh footprint
(IoU >= 0.95) and are the sim collider; mass, COM and inertia are explicit from the mesh at uniform density (COM at the
frame origin) and used by both the planner (ObjectGeometry) and the sim (object_set.mass_properties); grasp at -30 mm
on the handle for the label config and the declutter rule. Needs trimesh / scipy (IsaacLab venv) for the mesh checks."""
import math
import os
import sys

import numpy as np
import pytest

from ci_mpc_planner.c3plus import object_set as OS
from ci_mpc_planner.c3plus.lcs import ObjectGeometry

W = "ycb_wrench"


def test_one_model_for_planner_and_sim():
    assert OS.OBJECTS[W]["sim"] == "primitives" and OS.collision_meshes(W) is None
    co, ro = OS.collider_offsets(W)
    assert len(co) == len(ro) == len(OS.OBJECTS[W]["parts"])
    assert OS.spawn_z(W) == pytest.approx(OS.spec(W).half_height) == pytest.approx(0.00733)
    assert OS.z_push(W) == pytest.approx(0.00733)


def test_footprint_iou_vs_mesh():
    trimesh = pytest.importorskip("trimesh")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "objset"))
    from build_object_set import raster
    m = trimesh.load(OS.stl_path(W))
    res = 0.0005
    g, lo = raster(np.asarray(m.vertices), np.asarray(m.faces), res, pad=4)
    X, Y = np.meshgrid(lo[0] + np.arange(g.shape[1]) * res, lo[1] + np.arange(g.shape[0]) * res)
    b = np.zeros(g.shape, bool)
    for p in OS.spec(W).parts:
        b |= (abs(X - p.pos[0]) <= p.size[0] + 1e-6) & (abs(Y - p.pos[1]) <= p.size[1] + 1e-6)
    iou = (b & g).sum() / (b | g).sum()
    print("wrench footprint IoU", iou)
    assert iou >= 0.95


def test_mass_properties_from_mesh():
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.load(OS.stl_path(W))
    m.density = OS.OBJECTS[W]["mass"] / m.volume
    mp = OS.mass_properties(W)
    np.testing.assert_allclose(mp["com"], m.center_mass, atol=1e-6)
    np.testing.assert_allclose(mp["inertia"], m.moment_inertia, rtol=1e-3, atol=1e-9)
    assert math.hypot(*mp["com"][:2]) < 1e-6                       # COM at the frame origin (0 mm)
    # principal axes / moments reproduce the tensor
    from scipy.spatial.transform import Rotation
    qw, x, y, z = mp["principal_axes_wxyz"]
    R = Rotation.from_quat([x, y, z, qw]).as_matrix()
    np.testing.assert_allclose(R @ np.diag(mp["principal_moments"]) @ R.T, mp["inertia"], atol=1e-9)
    half = OS.mass_properties(W, 0.126)
    np.testing.assert_allclose(half["inertia"], 0.5 * np.array(mp["inertia"]), rtol=1e-12)


def test_planner_uses_explicit_mass_properties():
    g = ObjectGeometry(OS.spec(W), 3)
    np.testing.assert_allclose(g.com, OS.OBJECTS[W]["com"])
    np.testing.assert_allclose(g.inertia, OS.OBJECTS[W]["inertia"])
    g2 = ObjectGeometry(OS.spec(W, 0.5), 3)                       # planner mass override scales the inertia
    np.testing.assert_allclose(g2.inertia, np.array(OS.OBJECTS[W]["inertia"]) * 0.5 / 0.252)


def test_other_objects_keep_derived_mass_properties():
    for n in ("pin", "nut_m8", "cube_wood", "pa_T"):
        assert OS.mass_properties(n) is None
        assert OS.spec(n).com is None and OS.spec(n).inertia is None


def test_grasp_minus_30_mm_label_and_rule():
    from ci_mpc_planner.episode_rules import grasp_areas
    assert grasp_areas()["objects"][W]["grasp_xy_mm"] == [-30.0, 0.0]
    (gx, gy, ax, hw, slide), = OS.grasp_parts(W)
    assert (gx, gy) == (-0.030, 0.0) and ax == pytest.approx(math.pi / 2)
    assert 0.005 < hw < 0.012 and slide <= 0.010
