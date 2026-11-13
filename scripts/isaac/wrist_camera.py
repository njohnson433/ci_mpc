# Simulated Orbbec Gemini 305 on the FR3 hand (loaded with runpy by headless_impedance_sim.py --camera).
# Config: ci_mpc_perception/config/gemini305_sim.yaml (mount pose, resolution, FOV; shared with the ROS nodes).
#   add_camera(stage, cfg)      before Play: camera body (box collider, 68 g) + camera prim under fr3_hand.
#                               Color and depth come from one camera pose (= the driver's depth-to-color alignment).
#   add_camera_graph(cfg)       after Play: render product + ROS 2 publishers (sim time):
#                                 /camera/color/image_raw (rgb8), /camera/color/camera_info,
#                                 /sim/camera/depth (32FC1 [m], noise-free; ci_mpc_perception depth_noise turns it
#                                 into the driver's /camera/depth/image_raw, 16UC1 [mm], with stereo noise)
# Topic names follow OrbbecSDK_ROS2 (camera_name "camera").
#
# Bracket with several cameras (config with `mount` + `cameras`, e.g. wrist_mount_2x_gemini_sim.yaml, via
# headless_impedance_sim.py --camera-config): bracket mesh (visual only) + per camera an optical-frame xform, a USD
# camera and a box collider around the body; topics <name>/color/image_raw, <name>/color/camera_info,
# sim/<name>/depth, frame <name>_color_optical_frame.
#   Snapshot(cam_paths, out_dir)  after Play: .poll(sim_t) saves one RGB png + depth npy per camera (and an overview
#                                 from a camera attached to the hand) once sim time passes `at`, then stops.
import math

import numpy as np
import omni.graph.core as og
import yaml
from usdrt import Sdf as UsdrtSdf
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

HAND = ("/fr3/Geometry/base/fr3_link0/fr3_link1/fr3_link2/fr3_link3/fr3_link4/fr3_link5/fr3_link6/fr3_link7/"
        "fr3_link8/fr3_hand")
CONFIG = "/home/njohnson/franka_ros2_ws/src/ci_mpc/ci_mpc_perception/config/gemini305_sim.yaml"
GRAPH = "/Graph/WristCamera"


def load(path=CONFIG):
    return yaml.safe_load(open(path))


def optical_in_hand(cam):
    """4x4 pose of the optical frame (z forward, x right, y down) in the hand frame."""
    a = -math.radians(cam["tilt_deg"])  # rotate the view direction from the tool axis towards -x (the fingers)
    z = np.array([math.sin(a), 0.0, math.cos(a)])
    x = np.array([0.0, 1.0, 0.0])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = cam["position"]
    return T


def _xform(prim, T):
    # USD uses row vectors: the matrix is the transpose of the column-vector convention
    UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*T.T.flatten().tolist()))


def add_lights(stage):
    """The FR3 scene has no lights (fine for physics, black for a camera): soft dome + a tilted distant light."""
    if not stage.GetPrimAtPath("/Lights/Dome").IsValid():
        UsdLux.DomeLight.Define(stage, "/Lights/Dome").CreateIntensityAttr(400.0)
        sun = UsdLux.DistantLight.Define(stage, "/Lights/Sun")
        sun.CreateIntensityAttr(1500.0)
        sun.CreateAngleAttr(2.0)
        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 20.0, 0.0))


def _usd_camera(stage, path, cam):
    usd_cam = UsdGeom.Camera.Define(stage, path)
    _xform(usd_cam.GetPrim(), np.diag([1.0, -1.0, -1.0, 1.0]))   # USD camera looks along -Z with +Y up
    ha = 20.955
    usd_cam.CreateHorizontalApertureAttr(ha)
    usd_cam.CreateVerticalApertureAttr(ha * cam["height"] / cam["width"])
    usd_cam.CreateFocalLengthAttr(ha / (2 * math.tan(math.radians(cam["hfov_deg"]) / 2)))
    usd_cam.CreateClippingRangeAttr(Gf.Vec2f(cam["near"] * 0.5, cam["far"]))
    return usd_cam


def _read_stl(path):
    """Binary STL -> (points Nx3, face counts, face indices)."""
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw, np.uint32, 1, 80)[0])
    rec = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n, offset=84)
    pts = rec["v"].reshape(-1, 3).astype(float)
    return pts, [3] * n, list(range(3 * n))


def add_mount_cameras(stage, cfg):
    """Camera bracket on the hand (cfg: mount + cameras + camera). Returns the USD camera paths."""
    add_lights(stage)
    mount, cam = cfg["mount"], cfg["camera"]
    root_path = HAND + "/wrist_mount"
    root = UsdGeom.Xform.Define(stage, root_path)
    c = math.radians(mount.get("clock_deg", 0.0))
    T_m = np.eye(4)
    T_m[:2, :2] = [[math.cos(c), -math.sin(c)], [math.sin(c), math.cos(c)]]
    _xform(root.GetPrim(), T_m)
    sp = float(mount.get("hand_spacer", 0.0))
    if sp:                   # the bracket ring sits between flange and hand: move the hand out along the flange z
        j = UsdPhysics.Joint(stage.GetPrimAtPath("/fr3/Physics/fr3_hand_joint"))
        p0 = j.GetLocalPos0Attr().Get()
        j.GetLocalPos0Attr().Set(Gf.Vec3f(p0[0], p0[1], p0[2] + sp))
        print(f"[sim] hand spacer: fr3_hand_joint localPos0 z {p0[2]:.4f} -> {p0[2] + sp:.4f} m (use the controller "
              f"config with the matching fr3_spacer<mm>.urdf: scripts/isaac/make_spacer_urdf.py)", flush=True)
    pts, counts, idx = _read_stl(mount["mesh"])
    mesh = UsdGeom.Mesh.Define(stage, root_path + "/bracket")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(idx)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.08, 0.09)])
    paths = []
    sx, sy, sz = cam["body_size"]
    m = cam.get("collider_margin", 0.0)
    for k in cfg["cameras"]:
        z = np.array(k["z_axis"], float)
        z /= np.linalg.norm(z)
        x = np.array(k["x_axis"], float)
        x -= (x @ z) * z
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = k["position"]
        base = f"{root_path}/{k['name']}"
        _xform(UsdGeom.Xform.Define(stage, base).GetPrim(), T)
        _usd_camera(stage, base + "/camera", cam)
        body = UsdGeom.Cube.Define(stage, base + "/body")
        T_b = np.diag([sx + 2 * m, sy + 2 * m, sz + 2 * m, 1.0])
        T_b[:3, 3] = T[:3, :3].T @ (np.array(k["body_centre"]) - T[:3, 3])
        _xform(body.GetPrim(), T_b)
        body.CreateSizeAttr(1.0)
        body.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.15, 0.15)])
        body.CreatePurposeAttr("guide")       # collider only; the bracket mesh is the visual
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(
            cam["body_mass"] + mount.get("mass", 0.0) / len(cfg["cameras"]))
        paths.append(base + "/camera")
        print(f"[sim] wrist camera {k['name']} (Gemini 305 sim, bracket clock {mount.get('clock_deg', 0.0)} deg): "
              f"{cam['width']}x{cam['height']}, HFOV {cam['hfov_deg']} deg, optical centre {k['position']} in the "
              f"mount frame, view {np.round(z, 3).tolist()}", flush=True)
    return paths


def static_optical_pose(k):
    """4x4 optical-frame pose (z forward, x right, y down) of a static camera from eye / target (world up = +z)."""
    if "T_base_optical" in k:          # calibrated pose (scripts/real calibration session), overrides eye / target
        return np.array(k["T_base_optical"], float)
    eye, tgt = np.array(k["eye"], float), np.array(k["target"], float)
    z = tgt - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = eye
    return T


def add_static_cameras(stage, cfg):
    """cfg["static_cameras"]: cameras fixed in the world (e.g. the ZED over the table). Returns the USD camera paths."""
    paths = []
    for k in cfg.get("static_cameras", []):
        base = f"/StaticCameras/{k['name']}"
        _xform(UsdGeom.Xform.Define(stage, base).GetPrim(), static_optical_pose(k))
        _usd_camera(stage, base + "/camera", k)
        paths.append(base + "/camera")
        print(f"[sim] static camera {k['name']}: {k['width']}x{k['height']}, HFOV {k['hfov_deg']} deg, pose "
              f"{('eye ' + str(k['eye']) + ' -> ' + str(k['target'])) if 'eye' in k else 'T_base_optical (calibrated)'}",
              flush=True)
    return paths


def add_camera(stage, cfg=None):
    cfg = cfg or load()
    if "cameras" in cfg:
        return add_mount_cameras(stage, cfg) + add_static_cameras(stage, cfg)
    add_lights(stage)
    cam = cfg["camera"]
    T_opt = optical_in_hand(cam)
    root = UsdGeom.Xform.Define(stage, HAND + "/gemini305")
    _xform(root.GetPrim(), T_opt)
    # USD camera looks along -Z with +Y up: optical frame with y and z flipped
    usd_cam = UsdGeom.Camera.Define(stage, HAND + "/gemini305/camera")
    _xform(usd_cam.GetPrim(), np.diag([1.0, -1.0, -1.0, 1.0]))
    ha = 20.955
    usd_cam.CreateHorizontalApertureAttr(ha)
    usd_cam.CreateVerticalApertureAttr(ha * cam["height"] / cam["width"])
    usd_cam.CreateFocalLengthAttr(ha / (2 * math.tan(math.radians(cam["hfov_deg"]) / 2)))
    usd_cam.CreateClippingRangeAttr(Gf.Vec2f(cam["near"] * 0.5, cam["far"]))
    # body: behind the optical center along -z
    body = UsdGeom.Cube.Define(stage, HAND + "/gemini305/body")
    sx, sy, sz = cam["body_size"]
    T_body = np.diag([sx, sy, sz, 1.0])
    T_body[2, 3] = -sz / 2 - 0.001
    _xform(body.GetPrim(), T_body)
    body.CreateSizeAttr(1.0)
    body.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.15, 0.15)])
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(cam["body_mass"])
    f_px = cam["width"] / (2 * math.tan(math.radians(cam["hfov_deg"]) / 2))
    print(f"[sim] wrist camera (Gemini 305 sim): {cam['width']}x{cam['height']}, HFOV {cam['hfov_deg']} deg "
          f"(f {f_px:.1f} px), at {cam['position']} in the hand frame, tilt {cam['tilt_deg']} deg", flush=True)
    return HAND + "/gemini305/camera"


def add_camera_graph(cfg=None, render_hz=60):
    """render_hz: app updates per sim second (each renders once and steps physics 4 x at 240 Hz; measured)."""
    cfg = cfg or load()
    if "cameras" in cfg:
        for k in cfg["cameras"]:
            _camera_graph(f"{GRAPH}_{k['name']}", f"{HAND}/wrist_mount/{k['name']}/camera", cfg["camera"],
                          f"{k['name']}/color", f"sim/{k['name']}/depth", f"{k['name']}_color_optical_frame",
                          render_hz)
        for k in cfg.get("static_cameras", []):
            _camera_graph(f"{GRAPH}_{k['name']}", f"/StaticCameras/{k['name']}/camera", k,
                          f"{k['name']}/color", f"sim/{k['name']}/depth", f"{k['name']}_color_optical_frame",
                          render_hz)
        return
    cam = cfg["camera"]
    _camera_graph(GRAPH, HAND + "/gemini305/camera", cam, "camera/color", "sim/camera/depth", cam["frame_id"],
                  render_hz)


def _camera_graph(graph, cam_path, cam, color_ns, depth_topic, frame, render_hz):
    skip = max(0, int(round(render_hz / cam["rate"])) - 1)
    og.Controller.edit(
        {"graph_path": graph, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("Tick", "omni.graph.action.OnPlaybackTick"),
                ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("Color", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("Depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("Info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("RenderProduct.inputs:cameraPrim", [UsdrtSdf.Path(cam_path)]),
                ("RenderProduct.inputs:width", cam["width"]),
                ("RenderProduct.inputs:height", cam["height"]),
                ("Color.inputs:type", "rgb"),
                ("Color.inputs:topicName", f"{color_ns}/image_raw"),
                ("Color.inputs:frameId", frame),
                ("Color.inputs:frameSkipCount", skip),
                ("Depth.inputs:type", "depth"),
                ("Depth.inputs:topicName", depth_topic),
                ("Depth.inputs:frameId", frame),
                ("Depth.inputs:frameSkipCount", skip),
                ("Info.inputs:topicName", f"{color_ns}/camera_info"),
                ("Info.inputs:frameId", frame),
                ("Info.inputs:frameSkipCount", skip),
            ],
            og.Controller.Keys.CONNECT: [
                ("Tick.outputs:tick", "RenderProduct.inputs:execIn"),
                ("RenderProduct.outputs:execOut", "Color.inputs:execIn"),
                ("RenderProduct.outputs:execOut", "Depth.inputs:execIn"),
                ("RenderProduct.outputs:execOut", "Info.inputs:execIn"),
                ("RenderProduct.outputs:renderProductPath", "Color.inputs:renderProductPath"),
                ("RenderProduct.outputs:renderProductPath", "Depth.inputs:renderProductPath"),
                ("RenderProduct.outputs:renderProductPath", "Info.inputs:renderProductPath"),
            ],
        },
    )
    print(f"[sim] wrist camera graph {graph}: color/depth/camera_info at ~{render_hz / (skip + 1):.0f} Hz", flush=True)


class Snapshot:
    """One RGB png + depth npy per camera (and an overview png) once sim time passes `at` (after Play)."""

    def __init__(self, stage, cam_paths, out_dir, at=2.0, res=(640, 400)):
        import os
        os.makedirs(out_dir, exist_ok=True)
        self.out, self.at, self.res, self.done = out_dir, at, res, False
        # overview camera attached to the hand: looks at the bracket / fingers from the side
        ov = HAND + "/snapshot_overview"
        usd_cam = UsdGeom.Camera.Define(stage, ov)
        usd_cam.CreateFocalLengthAttr(18.0)
        usd_cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
        eye, target = np.array([0.30, -0.42, -0.10]), np.array([0.0, 0.0, 0.07])
        zc = eye - target
        zc /= np.linalg.norm(zc)
        xc = np.cross(np.array([0.0, 0.0, -1.0]), zc)    # hand -z (towards the robot) is "up" in the image
        xc /= np.linalg.norm(xc)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xc, np.cross(zc, xc), zc, eye
        _xform(usd_cam.GetPrim(), T)
        self.cams = [(p.split("/")[-2], p) for p in cam_paths] + [("overview", ov)]

    def attach(self):
        import omni.replicator.core as rep
        self.annots = []
        for name, path in self.cams:
            rp = rep.create.render_product(path, (1024, 768) if name == "overview" else self.res)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach([rp])
            dep = None
            if name != "overview":
                dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                dep.attach([rp])
            self.annots.append((name, rgb, dep))

    def poll(self, sim_t):
        import os
        if self.done or sim_t < self.at:
            return
        out = []
        for name, rgb, dep in self.annots:
            img = rgb.get_data()
            if img is None or not hasattr(img, "shape") or img.size == 0:
                return                                      # renderer warming up
            out.append((name, np.asarray(img)[..., :3].astype(np.uint8), None if dep is None else np.asarray(dep.get_data())))
        from PIL import Image
        for name, img, d in out:
            Image.fromarray(img).save(os.path.join(self.out, f"{name}_rgb.png"))
            if d is not None:
                np.save(os.path.join(self.out, f"{name}_depth.npy"), d.astype(np.float32))
                fin = np.isfinite(d) & (d > 0)
                print(f"[sim] snapshot {name}: depth valid {fin.mean():.2f}, range "
                      f"{(d[fin].min() if fin.any() else float('nan')):.3f}-{(d[fin].max() if fin.any() else float('nan')):.3f} m",
                      flush=True)
        print(f"[sim] snapshot saved at sim {sim_t:.2f} s -> {self.out}", flush=True)
        self.done = True
