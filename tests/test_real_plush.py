"""Plush toy in D455 depth (agentic_sim.real_plush): found from heights, block detections on it dropped."""

import glob
import os
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from agentic_sim import real_plush as rp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def table(rng):
    xy = rng.uniform([-0.05, -0.35], [0.55, 0.40], (60000, 2))
    return np.c_[xy, rng.normal(0.0, 0.0015, len(xy))]


def plush_cloud(x, y, yaw, rng, upright=True):
    """The camera's view of the toy: tram roof (rounded edges) and, upright, the dog's head on one end. Fallen on
    its side: the tram's side (57 mm high) with the head beside it."""
    L, W, B = (0.086, 0.057, 0.048) if upright else (0.086, 0.095, 0.057)   # depth edges lose a few mm
    u, v = rng.uniform(-L / 2, L / 2, 4000), rng.uniform(-W / 2, W / 2, 4000)
    z = B - 0.01 * ((np.abs(u) / (L / 2)) ** 6 + (np.abs(v) / (W / 2)) ** 6)
    if upright:
        hu, hv = rng.uniform(-0.025, 0.025, (2, 2000))
        k = np.hypot(hu, hv) < 0.025
        hz = B + 0.025 + np.sqrt(np.maximum(0.025 ** 2 - hu ** 2 - hv ** 2, 0))
        u, v, z = np.r_[u, hu[k] + 0.012], np.r_[v, hv[k]], np.r_[z, hz[k]]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * u - s * v, y + s * u + c * v, z], 1)


def block_cloud(x, y, rng):
    u, v = rng.uniform(-0.0147, 0.0147, (2, 400))
    return np.stack([x + u, y + v, np.full_like(u, 0.0295)], 1)


def test_plush_pose_and_head():
    rng = np.random.default_rng(1)
    pts = np.r_[table(rng), plush_cloud(0.30, -0.12, math.radians(57), rng), block_cloud(0.25, 0.15, rng)]
    plushes, _, info = rp.detect(pts)
    assert len(plushes) == 1 and abs(info["table_z_mm"]) < 1
    p = plushes[0]
    assert math.hypot(p["x"] - 0.30, p["y"] + 0.12) < 0.006
    assert abs(((math.degrees(p["yaw"]) - 57) + 90) % 180 - 90) < 6
    assert 85 <= p["height_mm"] <= 105 and p["upright"]
    # the head sits on the +u end of the tram (12 mm off centre along the long axis)
    along = (p["head"][0] - p["x"]) * math.cos(math.radians(57)) + (p["head"][1] - p["y"]) * math.sin(math.radians(57))
    assert along > 0.005


def test_fallen_plush_is_still_found_and_flagged():
    rng = np.random.default_rng(2)
    plushes, _, _ = rp.detect(np.r_[table(rng), plush_cloud(0.25, 0.0, 0.3, rng, upright=False)])
    assert len(plushes) == 1 and not plushes[0]["upright"]


def test_blocks_arm_and_hand_are_not_plushes():
    rng = np.random.default_rng(3)
    arm = np.c_[rng.uniform([0.10, 0.03], [0.16, 0.09], (3000, 2)), rng.uniform(0.0, 0.18, 3000)]
    pts = np.r_[table(rng), block_cloud(0.30, 0.20, rng), block_cloud(0.33, 0.20, rng), arm]
    plushes, rejected, _ = rp.detect(pts)
    assert plushes == []
    assert any("too tall" in r["why"] for r in rejected)


def test_a_look_from_the_start_pose_leaves_the_arm_out_and_keeps_the_blocks():
    from agentic_sim.real_d455 import Camera
    from agentic_sim.real_kinematics import ARM, ArmModel
    from agentic_sim.real_route_fake import CHANNEL

    mid = {j: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 1047, "range_max": 3047}
           for i, j in enumerate((*ARM, "gripper"))}
    arm = ArmModel(mid, ROOT).segments(CHANNEL)
    rng = np.random.default_rng(5)
    surface = []                                      # the raised arm as the depth camera sees it
    for a, b, r in arm:
        s, d = rng.uniform(0, 1, (800, 1)), rng.normal(size=(800, 3))
        surface.append(a + s * (b - a) + d / np.linalg.norm(d, axis=1, keepdims=True) * 0.8 * r)
    block = block_cloud(0.30, 0.20, rng)
    assert len(rp.away_from_arm(np.concatenate(surface), arm)) == 0
    assert len(rp.away_from_arm(block, arm)) == len(block)
    assert rp.detect(rp.away_from_arm(np.r_[table(rng), block, *surface], arm))[0] == []
    cam = Camera({"fx": 385.0, "fy": 385.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480},
                 [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], [0.40, 0.19, 0.58])
    vv, uu = np.mgrid[0:480, 0:640]
    rays = cam.rays(np.stack([uu.ravel(), vv.ravel()], 1))
    depth = (-cam.t[2] / rays[:, 2]).reshape(480, 640).astype(np.float32)      # the bare table
    ee, block = arm[-2][1], [0.30, 0.20, 0.0]
    (ue, ve), (ub, vb) = cam.project([ee, block]).astype(int)
    depth[ve - 2:ve + 3, ue - 2:ue + 3] = ((np.asarray(ee) - cam.t) @ cam.R)[2]  # the gripper seen there
    behind = [ee[0] + 0.03, ee[1], 0.0]               # the table just behind the raised gripper in the image
    ut, vt = cam.project([behind])[0].astype(int)
    near = cam.project([ee])[0].astype(int) + [0, 7]   # a block top right beside the gripper in the image
    depth[near[1], near[0]] = ((cam.points([near], [depth[near[1], near[0]]])[0] + [0, 0, 0.03] - cam.t) @ cam.R)[2]
    mask = rp.arm_mask(depth, cam, arm)
    assert mask[ve, ue] and not mask[vb, ub] and not mask[vt, ut] and not mask[near[1], near[0]]


def test_block_detections_on_the_plush_are_dropped():
    p = {"x": 0.30, "y": -0.12, "yaw": 0.0, "size_mm": [90.0, 60.0]}
    blocks = [{"x": 0.33, "y": -0.10}, {"x": 0.30, "y": -0.16}, {"x": 0.25, "y": 0.15}]
    assert rp.drop_blocks_on(blocks, [p]) == [blocks[2]]


@pytest.mark.skipif(not glob.glob(str(ROOT / "outputs/d455/*.npz")), reason="no saved D455 frames on this machine")
def test_no_plush_in_the_saved_lab_frames():
    from agentic_sim.real_place import camera_from_pose
    # the frames span camera mounts (12/01 re-mounted): each must be plush-free under one of the fitted poses
    cams = [camera_from_pose(p) for p in sorted(glob.glob(str(ROOT / "outputs/d455/pose_*.json")))]
    # from 12/06 on, rig-setup's recognition check saves frames with the plush laid out on purpose: not these
    cutoff = 1796486400.0   # 2026-12-06 00:00 local
    with_plush = {"locate-161319.npz", "locate-161332.npz"}   # 12/04: the plush sat in the pink tray (missed then: footprint
                                                             # under 65 mm)
    for f in sorted(f for f in glob.glob(str(ROOT / "outputs/d455/*.npz"))
                    if os.path.getmtime(f) < cutoff and os.path.basename(f) not in with_plush):
        depth = np.load(f)["depth"]
        assert any(rp.detect(rp.mount_points(depth, cam))[0] == [] for cam in cams), f


def test_grasp_plan_closes_across_the_head_from_the_base_side():
    """The program grasp (11/30): fingers radial, the fixed finger just outside the head on the base side, the grasp
    centre below the detected top; radial / tangential parameters shift it."""
    plush = {"x": 0.21, "y": 0.13, "z_top": 0.105, "head": [0.22, 0.13], "upright": True}
    p = {k: v for k, v in rp.grasp_params().items() if k != "states"} | {"radial_mm": 0.0, "tangential_mm": 0.0}
    plan = rp.grasp_plan(plush, (0.0, 0.0), p)
    r = math.atan2(0.13, 0.22)
    assert abs(plan["yaw"] - r) < 1e-9
    x, y, z = plan["xyz"]
    along = (x - 0.22) * math.cos(r) + (y - 0.13) * math.sin(r)
    fixed_face = along - rp.CENTRE_TO_FIXED_M                       # base side of the grasp centre
    assert abs(fixed_face + (p["head_radius_mm"] + p["fixed_clear_mm"]) / 1000) < 1e-9
    assert abs(z - (0.105 - p["below_top_mm"] / 1000)) < 1e-9 and plan["lift_z"] > z and plan["hover_z"] > 0.105
    moved = rp.grasp_plan(plush, (0.0, 0.0), dict(p, radial_mm=10.0, tangential_mm=-5.0))
    d = np.subtract(moved["xyz"][:2], plan["xyz"][:2])
    assert abs(d @ [math.cos(r), math.sin(r)] - 0.010) < 1e-9 and abs(d @ [-math.sin(r), math.cos(r)] + 0.005) < 1e-9


P1_STATES = {"sitting": {"radial_mm": -10.0, "tangential_mm": 0.0, "below_top_mm": 23.0, "open_pct": 37.0},
             "tilted": {"radial_mm": 5.0, "tangential_mm": -7.0, "below_top_mm": 14.0, "open_pct": 37.0},
             "side": {"radial_mm": -4.0, "tangential_mm": 0.0, "side_z_mm": {"dog": 36.0, "tram": 48.0},
                      "side_near_margin_mm": 25.0, "open_pct": 37.0}}


def test_the_grasp_follows_the_resting_state_and_on_its_side_takes_the_part_nearer_the_arm():
    """p1 (12/01 demonstrations): sitting -> the head; tilted -> the tram's top end, shallower; side -> the dog,
    unless it lies more than side_near_margin_mm farther out than the tram, at its own height over the table.
    p2 (the config since 12/02, MuJoCo): on its side always the tram."""
    g = rp.grasp_params() | {"states": P1_STATES}
    sit = rp.grasp_plan({"x": 0.25, "y": 0.10, "z_top": 0.095, "height_mm": 95.0, "head": [0.25, 0.10],
                         "state": "sitting"}, (0.0, 0.0), g)
    tilt = rp.grasp_plan({"x": 0.25, "y": 0.10, "z_top": 0.090, "height_mm": 90.0, "head": [0.25, 0.10],
                          "state": "tilted"}, (0.0, 0.0), g)
    assert sit["state"] == "sitting" and math.isclose(sit["xyz"][2], 0.095 - P1_STATES["sitting"]["below_top_mm"] / 1000)
    assert math.isclose(tilt["xyz"][2], 0.090 - P1_STATES["tilted"]["below_top_mm"] / 1000)
    side = {"x": 0.26, "y": 0.10, "z_top": 0.064, "height_mm": 64.0, "head": [0.26, 0.10], "state": "side"}
    near = side | {"parts": {"dog": [0.25, 0.10], "tram": [0.27, 0.10]}}
    near_dog = rp.grasp_plan(near, (0.0, 0.0), g)
    far_dog = rp.grasp_plan(side | {"parts": {"dog": [0.30, 0.10], "tram": [0.25, 0.10]}}, (0.0, 0.0), g)
    assert near_dog["part"] == "dog" and far_dog["part"] == "tram"
    assert math.isclose(near_dog["xyz"][2], 0.036, abs_tol=1e-9) and math.isclose(far_dog["xyz"][2], 0.048, abs_tol=1e-9)
    assert abs(math.hypot(far_dog["xyz"][0] - 0.25, far_dog["xyz"][1] - 0.10) - 0.004) < 1e-3   # radial -4 mm
    assert {sit["open_pct"], tilt["open_pct"], near_dog["open_pct"]} == {37.0}
    assert rp.grasp_plan(near, (0.0, 0.0))["part"] == "tram"


def test_a_box_shaped_part_is_gripped_across_its_short_side_with_the_jaw_opened_for_it():
    """p2 candidate (12/01 MuJoCo): the tram's end standing up (60 x 50 mm) or the tram on its side (90 x 50 mm) is
    gripped across its short side, the fixed finger fixed_clear_mm outside it, the jaw opened for the width."""
    g = {k: v for k, v in rp.grasp_params().items() if k != "states"} | {
        "radial_mm": 0.0, "tangential_mm": 0.0, "below_top_mm": 14.0, "part_size_mm": [60.0, 50.0],
        "open_across": "short", "open_pct": 37.0, "open_margin_mm": 6.0,
        "open_gap_mm": [[30, 46.8], [37, 56.9], [45, 67.7], [50, 74.0], [55, 79.9], [60, 85.3]]}
    tilt = {"x": 0.25, "y": 0.0, "z_top": 0.09, "height_mm": 90.0, "head": [0.25, 0.0], "top_xy": [0.25, 0.0],
            "top_yaw": math.radians(20.0), "state": "tilted"}
    plan = rp.grasp_plan(tilt, (0.0, 0.0), {"states": {"tilted": g}} | g)
    # the opening direction is the short axis (long axis + 90 deg), the sign nearer the radial (0 deg here)
    assert abs(((math.degrees(plan["yaw"]) - (20.0 + 90.0 + 180.0)) + 90) % 180 - 90) < 1e-6
    shift = (25.0 + g["fixed_clear_mm"]) / 1000 - rp.CENTRE_TO_FIXED_M
    u = np.array([math.cos(plan["yaw"]), math.sin(plan["yaw"])])
    assert np.allclose(plan["xyz"][:2], np.array([0.25, 0.0]) - u * shift, atol=1e-9)
    need = 2 * 25.0 + g["fixed_clear_mm"] + 6.0                       # 60 mm gap -> between 37 % and 45 %
    assert 37.0 < plan["open_pct"] < 45.0 and math.isclose(np.interp(plan["open_pct"], [37, 45], [56.9, 67.7]), need)


def test_a_leaning_tram_is_gripped_by_the_centre_to_top_direction_not_its_square_top_outline():
    """12/02 real p2: tilted 1/4, the jaw ~90 deg off on the three misses. The leaning tram's top outline reads near
    square (12/01: 52-60 x 48-56 mm) and its top_yaw a grid direction; the lean (footprint centre -> top) does not."""
    g = {k: v for k, v in rp.grasp_params().items() if k != "states"} | {
        "radial_mm": 0.0, "tangential_mm": 0.0, "below_top_mm": 26.0, "lean_back_mm": 20.0, "open_margin_mm": 16.0}
    # leaning towards +y, 40 deg off the radial (+x); top_yaw says 0 (a grid direction)
    lean = np.array([math.cos(math.radians(40.0)), math.sin(math.radians(40.0))])
    tilt = {"x": 0.25, "y": 0.10, "z_top": 0.09, "height_mm": 88.0, "yaw": 0.0, "top_yaw": 0.0, "state": "tilted",
            "top_xy": (np.array([0.25, 0.10]) + 0.03 * lean).tolist()}
    for grip, off in (("across", 90.0), ("along", 0.0)):
        p = g | {"lean_grip": grip}
        plan = rp.grasp_plan(tilt, (0.0, 0.0), {"states": {"tilted": p}} | p)
        assert abs((math.degrees(plan["yaw"]) - 40.0 - off + 90) % 180 - 90) < 1e-6
        # the grasp centre 20 mm back from the top towards the footprint centre, the jaw opened past the 60 mm part
        assert np.allclose(plan["head"], np.array(tilt["top_xy"]) - 0.020 * lean)
        assert plan["open_pct"] > 50.0 and math.isclose(plan["xyz"][2], 0.09 - 0.026)


def test_a_toy_tipped_back_is_gripped_with_the_jaws_opening_along_its_window_band():
    """12/03 real p3: tilted 0/3, the toy dog-up and tipped back about the tram's long axis; the centre -> top lean
    was 8-14 mm and the jaw closed along the toy. p4 (lean_grip band): the opening along the green band (tram_yaw),
    at the top; without the band, the p3 lean grasp."""
    g = {k: v for k, v in rp.grasp_params().items() if k != "states"} | {
        "radial_mm": 0.0, "tangential_mm": 0.0, "lean_grip": "band", "lean_half_mm": 25.0, "lean_back_mm": 0.0,
        "below_top_mm": 26.0}
    params = {"states": {"tilted": g}} | g
    tilt = {"x": 0.25, "y": 0.10, "z_top": 0.085, "height_mm": 85.0, "yaw": 0.0, "top_yaw": 0.0, "state": "tilted",
            "top_xy": [0.245, 0.105], "tram_yaw": math.radians(60.0)}
    plan = rp.grasp_plan(tilt, (0.0, 0.0), params)
    assert abs((math.degrees(plan["yaw"]) - 60.0 + 90) % 180 - 90) < 1e-6          # the opening along the band
    assert np.allclose(plan["head"], [0.245, 0.105]) and math.isclose(plan["xyz"][2], 0.085 - 0.026)
    p3 = params | {"lean_grip": "across", "states": {"tilted": g | {"lean_grip": "across"}}}
    no_band = dict(tilt, tram_yaw=None)
    assert math.isclose(rp.grasp_plan(no_band, (0.0, 0.0), params)["yaw"], rp.grasp_plan(no_band, (0.0, 0.0), p3)["yaw"])


def test_the_top_outline_of_a_tram_standing_on_its_end_is_its_end_face_not_the_head_below():
    """Tilted (rigid model in MuJoCo, 12/01): the top 12 mm are the tram's end face; the head sticks out lower."""
    rng = np.random.default_rng(7)
    a = math.radians(30.0)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    uv = rng.uniform([-0.030, -0.025], [0.030, 0.025], (4000, 2))           # 60 x 50 mm end face, long side at 30 deg
    end = uv @ R.T
    tram = np.c_[0.25 + end[:, 0], 0.10 + end[:, 1], np.full(4000, 0.090)]
    hu = rng.uniform(-0.024, 0.024, (2000, 2))
    head = np.c_[0.25 + 0.05 * math.cos(a + math.pi / 2) + hu[:, 0], 0.10 + 0.05 * math.sin(a + math.pi / 2) + hu[:, 1],
                 0.060 + rng.uniform(0, 0.015, 2000)]
    plushes, _, _ = rp.detect(np.r_[table(rng), tram, head])
    assert len(plushes) == 1
    p = plushes[0]
    assert abs(((math.degrees(p["top_yaw"]) - 30.0) + 90) % 180 - 90) < 8.0
    assert math.hypot(p["top_xy"][0] - 0.25, p["top_xy"][1] - 0.10) < 0.006


def test_a_lower_sitting_cutoff_lets_the_top_colour_decide(monkeypatch):
    """12/08 finals venue: sitting read 84-87 mm with the dog's tan on top and was taken for tilted at 88 mm; 83 is the
    default since 12/11."""
    from types import SimpleNamespace
    cam = SimpleNamespace(project=lambda pts: np.array([[10.0, 10.0]]))
    tan = np.zeros((20, 20, 3), np.uint8); tan[:] = (80, 150, 200)        # BGR: the dog's head
    green = np.zeros((20, 20, 3), np.uint8); green[:] = (90, 120, 30)     # BGR: the tram's end
    monkeypatch.setattr(rp, "SITTING_MIN_MM", 88.0)                      # the old cutoff
    assert rp.rest_state((0.3, 0.1), 0.085, 85.0, tan, cam) == "tilted"   # below it, tilted whatever the top
    monkeypatch.setattr(rp, "SITTING_MIN_MM", 83.0)
    assert rp.rest_state((0.3, 0.1), 0.085, 85.0, tan, cam) == "sitting"
    assert rp.rest_state((0.3, 0.1), 0.085, 85.0, green, cam) == "tilted"
    assert rp.rest_state((0.3, 0.1), 0.080, 80.6, tan, cam) == "tilted"
