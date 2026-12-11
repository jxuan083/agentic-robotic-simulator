"""D455 block detection (agentic_sim.real_d455.detect) on synthetic aligned frames: a blurred top is completed by its
colour, a gripper's coloured tips next to its taller body are not a block."""

import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_sim import real_d455 as rd  # noqa: E402

CAM = rd.Camera({"fx": 385.0, "fy": 385.0, "cx": 320.0, "cy": 240.0}, [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], [0.25, 0.0, 0.55])
QUADS = {"pink": [[420, 330], [420, 150], [220, 150], [220, 330]]}   # image corners of a tray around (0.25, 0)


def frame(objects):
    """objects: (x, y, colour, height(r) mm as a function of the distance r from the centre in mm, half-side mm)."""
    vv, uu = np.mgrid[0:480, 0:640]
    pts = CAM.on_plane(np.stack([uu.ravel(), vv.ravel()], 1), 0.0)[:, :2].reshape(480, 640, 2)
    z = np.zeros((480, 640))
    hsv = np.zeros((480, 640, 3), np.uint8)
    hsv[...] = (0, 5, 180)                                        # grey table / tray floor
    for x, y, colour, height, half in objects:
        d = np.maximum(np.abs(pts[..., 0] - x), np.abs(pts[..., 1] - y)) * 1000
        inside = d <= half
        z = np.where(inside, np.maximum(z, height(d)), z)
        hsv[inside] = [int(v) for v in rd.COLOR_REF[colour]]
    rays = CAM.rays(np.stack([uu.ravel(), vv.ravel()], 1))
    depth = ((z.ravel() / 1000 - CAM.t[2]) / rays[:, 2]).reshape(480, 640).astype(np.float32)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), depth


def test_a_blurred_top_is_completed_by_its_colour():
    cone = lambda d: np.clip(29.0 - 0.9 * d, 0, None)              # peaks at 29 mm, only ~3 mm wide above 26 mm
    bgr, depth = frame([(0.25, 0.0, "blue", cone, 14.75)])
    blocks, _, _ = rd.detect(bgr, depth, CAM, QUADS)
    assert [b["color"] for b in blocks] == ["blue"]
    assert min(blocks[0]["size_mm"]) > 20 and np.hypot(blocks[0]["x"] - 0.25, blocks[0]["y"]) < 0.004


def test_coloured_gripper_tips_next_to_its_body_are_not_a_block():
    # 12/01 Thor: the orange jaw tips at park, only a small patch above TOP_MIN, the same orange around it a little
    # lower (colour growth alone would make it block-sized), the gripper body beside it 90 mm up
    around = (0.25, 0.02, "orange", lambda d: np.full_like(d, 24.0), 14.0)
    tips = (0.25, 0.02, "orange", lambda d: np.full_like(d, 30.0), 5.0)
    body = (0.25, -0.005, "orange", lambda d: np.full_like(d, 90.0), 12.0)
    bgr, depth = frame([around, tips, body])
    blocks, _, _ = rd.detect(bgr, depth, CAM, QUADS)
    assert [b for b in blocks if b["color"] == "orange" and min(b["size_mm"]) > 16] == []


def test_a_drifting_depth_is_scaled_back_onto_the_table():
    """12/01: the D455 depth read 3 % short / long over hours with the camera still; the table puts it right."""
    flat = lambda d: np.full_like(d, 29.5)
    bgr, depth = frame([(0.25, 0.0, "red", flat, 14.75)])
    for drift in (0.97, 1.0, 1.035):
        blocks, _, info = rd.detect(bgr, depth * np.float32(drift), CAM, QUADS)
        assert [b["color"] for b in blocks] == ["red"], drift
        assert abs(blocks[0]["height_mm"] - 29.5) < 1.5 and np.hypot(blocks[0]["x"] - 0.25, blocks[0]["y"]) < 0.003
        expect = (rd.MOUNT_TABLE_Z - CAM.t[2]) / (0.0 - CAM.t[2])      # the frame's table is at 0, the mount's at -1.6 mm
        assert abs(info["depth_scale"] * drift - expect) < 0.001


def test_something_tall_over_a_tray_says_where_it_is():
    """12/04 (Thor): a plush fallen on a tray corner read as a hand over the trays and the arm waited with no hint; the
    look now says which tray, where and how high."""
    hand = (0.28, 0.03, "orange", lambda d: np.full_like(d, 90.0), 30.0)
    bgr, depth = frame([hand])
    _, _, info = rd.detect(bgr, depth, CAM, QUADS)
    w = info["over_where"]
    assert info["occluded"] and w["tray"] == "pink" and abs(w["height_mm"] - 90) < 5
    assert np.hypot(w["xy"][0] - 0.28, w["xy"][1] - 0.03) < 0.01
    assert rd.detect(*frame([]), CAM, QUADS)[2]["over_where"] is None


def test_a_moved_tray_is_told_from_one_corner_found_off():
    from agentic_sim.real_locate import quad_shift_mm
    saved = {"pink": QUADS["pink"]}
    one_off = {"pink": [[420, 350], *QUADS["pink"][1:]]}            # one corner 20 px off
    moved = {"pink": [[u + 20, v] for u, v in QUADS["pink"]]}       # the tray pushed ~29 mm
    assert quad_shift_mm(CAM, saved, one_off)["pink"] < 5
    assert quad_shift_mm(CAM, saved, moved)["pink"] > 20
    # 12/11: the plush and blocks by the rim pulled two corners of the fit inward; pushed, the tray keeps its shape
    from agentic_sim.real_locate import quad_shape_off_mm
    pulled = {"pink": [[340, 330], [420, 260], *QUADS["pink"][2:]]}
    assert quad_shape_off_mm(CAM, saved, moved)["pink"] < 5
    assert quad_shape_off_mm(CAM, saved, pulled)["pink"] > 30


def test_a_broken_depth_image_is_told_from_a_good_one():
    """12/11 lab: the D455 depth went bad until the camera was plugged in again (blocky patches read metres away,
    the plush in the beige tray gone) while the colour image looked fine; a good one reads nothing that far."""
    hand = (0.28, 0.03, "orange", lambda d: np.full_like(d, 90.0), 30.0)
    _, depth = frame([(0.25, 0.0, "red", lambda d: np.full_like(d, 29.5), 14.75), hand])
    assert rd.depth_far_share(depth, QUADS) == 0.0
    broken = depth.copy()
    broken[160:260, 300:400] = 12.7                 # one patch on the tray read 12.7 m
    assert rd.depth_far_share(broken, QUADS) > rd.DEPTH_FAR_MAX
