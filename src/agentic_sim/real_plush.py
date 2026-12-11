"""The finals plush toy in D455 depth: a Shiba dog sitting in an Enoden 305 tram (docs/plush.md).

The block detector (agentic_sim.real_d455.detect) only keeps tops 26-45 mm above the table, so the plush (tram roof
~50 mm, the dog's head ~100 mm) is not a block; but its rounded tram edges and paws pass through that band and its
colours (dark green, pale yellow, light blue, tan) are block colours. So the plush is found first, from heights:

  mount-frame points (aligned depth, or the native depth PNG of a recorded episode) -> top-down height raster
  (max z per GRID_M cell, table height taken off) -> cells higher than MIN_Z -> connected parts. A part is the plush
  when its highest point and its footprint fit the toy; taller parts are the arm, a hand or the other base.

Each plush: centre and yaw of the footprint (the tram's long axis, mod 180 deg), its height, the head position
(the highest cells: which end the dog sits at). The block detections inside the footprint are dropped
(`drop_blocks_on`), and its image area is left out of the tray-occlusion check (`image_mask`).

`grasp_plan` turns a detection into the program grasp across the head (parameters in configs/real_plush.json "grasp").
"""

from __future__ import annotations

import json
import os
import math
from pathlib import Path

import cv2
import numpy as np

CONFIG = Path(__file__).resolve().parents[2] / "configs/real_plush.json"

from agentic_sim.plush import BODY_HEIGHT as BODY_M, ID as NAME, NAME_ZH  # noqa: E402,F401  (sizes: one place)
from agentic_sim.real_d455 import MOUNT_TABLE_Z  # noqa: E402  (z_top over the table, not the camera's table estimate)
GRID_M = 0.004
MIN_Z = 0.040                  # above a block on a tray floor (~35 mm) and the tray rims (~23 mm)
TOP_M = (0.050, 0.135)         # its highest point: 50 lying on its side, ~100 upright; the arm and hands are taller
LONG_M = (0.055, 0.130)        # footprint sides (depth edges smooth a few mm off, the head can overhang); 12/07: sitting
                               # near the tray's arm-side rim, some headings showed only 60-64 mm (65 refused it)
SHORT_M = (0.035, 0.110)       # 12/04: a plush cut by the image edge at the beige rim showed 89 x 38 mm (40 refused it)
UPRIGHT_M = 0.080              # top above this: sitting on the tram floor (as photographed); lower: fallen over
HEAD_BAND = 0.025
TOP_BAND_M = 0.012              # the highest part's own outline (tilted: the tram's end face, not the head below it)
AREA = ((-0.05, 0.55), (-0.35, 0.40))   # mount x / y range searched (the table in front of both arms)
BASE_CLEAR_M = 0.13           # nothing closer to the base is the plush: the folded arm at park (12/01: taken for it
                               # when the plush stood on end), inside the safe zone's inner radius (0.12 m) anyway


def mount_points(depth_m, cam, step=2):
    """Mount-frame points of an aligned depth image (metres per colour pixel; agentic_sim.real_d455.Camera)."""
    d = depth_m[::step, ::step]
    vv, uu = np.mgrid[0:depth_m.shape[0]:step, 0:depth_m.shape[1]:step]
    ok = d > 0.15
    return cam.points(np.stack([uu[ok], vv[ok]], 1), d[ok])


def native_points(depth_u16, units_m, intrinsics, depth_to_color, cam, step=2):
    """Mount-frame points of a recorded native depth image (manifest cameras.global.depth: intrinsics,
    depth_to_color rotation_column_major / translation_m) through the colour camera pose."""
    d = depth_u16[::step, ::step].astype(np.float32) * float(units_m)
    vv, uu = np.mgrid[0:depth_u16.shape[0]:step, 0:depth_u16.shape[1]:step]
    ok = d > 0.15
    z = d[ok]
    p = np.stack([(uu[ok] - intrinsics["cx"]) / intrinsics["fx"] * z,
                  (vv[ok] - intrinsics["cy"]) / intrinsics["fy"] * z, z], 1)
    R = np.asarray(depth_to_color["rotation_column_major"], float).reshape(3, 3, order="F")
    p = p @ R.T + np.asarray(depth_to_color["translation_m"], float)
    return p @ cam.R.T + cam.t


def detect(points, area=AREA):
    """Plush toys among mount-frame points. Returns (plushes, rejected, info); x / y / z_top in m, yaw in rad
    mod 180 deg (the tram's long axis), head = [x, y] of the dog's head."""
    (x0, x1), (y0, y1) = area
    p = points[(points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)]
    flat = p[np.abs(p[:, 2]) < 0.02, 2]
    table_z = float(np.median(flat)) if len(flat) > 500 else 0.0
    nx, ny = int(math.ceil((x1 - x0) / GRID_M)), int(math.ceil((y1 - y0) / GRID_M))
    ix = np.clip(((p[:, 0] - x0) / GRID_M).astype(int), 0, nx - 1)
    iy = np.clip(((p[:, 1] - y0) / GRID_M).astype(int), 0, ny - 1)
    h = np.full((nx, ny), -1.0)
    np.maximum.at(h, (ix, iy), p[:, 2] - table_z)
    occ = (h > MIN_Z).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # cells without a depth sample
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    plushes, rejected = [], []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * GRID_M ** 2 < 0.4 * SHORT_M[0] * LONG_M[0]:
            continue
        ci, cj = np.nonzero(labels == i)
        xy = np.stack([x0 + (ci + 0.5) * GRID_M, y0 + (cj + 0.5) * GRID_M], 1).astype(np.float32)
        hs = h[ci, cj]
        top = float(np.percentile(hs[hs > 0], 95)) if (hs > 0).any() else 0.0
        (cx, cy), (w, l), ang = cv2.minAreaRect(xy)
        long_, short = max(w, l) + GRID_M, min(w, l) + GRID_M
        why = None
        if math.hypot(cx, cy) < BASE_CLEAR_M:
            why = f"at the arm base (r {math.hypot(cx, cy) * 1000:.0f} mm): the folded arm at park"
        elif top > TOP_M[1]:
            why = f"too tall ({top * 1000:.0f} mm): arm / hand"
        elif top < TOP_M[0]:
            why = f"too low ({top * 1000:.0f} mm)"
        elif not (LONG_M[0] <= long_ <= LONG_M[1] and SHORT_M[0] <= short <= SHORT_M[1]):
            why = f"footprint {long_ * 1000:.0f}x{short * 1000:.0f} mm"
        if why:
            rejected.append({"x": float(cx), "y": float(cy), "why": why})
            continue
        a = math.radians(ang) if w >= l else math.radians(ang) + math.pi / 2
        head = xy[hs > top - HEAD_BAND].mean(0)
        top_cells = xy[hs > top - TOP_BAND_M]
        # the highest part's own outline (the head sitting; the tram's end when tilted): its long axis and size
        (_, _), (tw, tl), tang = cv2.minAreaRect(top_cells.astype(np.float32)) if len(top_cells) >= 3 else \
            ((0, 0), (0.0, 0.0), 0.0)
        top_yaw = (math.radians(tang) if tw >= tl else math.radians(tang) + math.pi / 2) % math.pi
        plushes.append({"color": NAME, "kind": NAME, "x": float(cx), "y": float(cy), "z_top": top + MOUNT_TABLE_Z,
                        "yaw": a % math.pi, "height_mm": round(top * 1000, 1),
                        "size_mm": [round(long_ * 1000, 1), round(short * 1000, 1)],
                        "head": [float(head[0]), float(head[1])], "upright": top > UPRIGHT_M, "source": "depth",
                        "top_yaw": top_yaw, "top_size_mm": [round((max(tw, tl) + GRID_M) * 1000, 1),
                                                            round((min(tw, tl) + GRID_M) * 1000, 1)],
                        "top_xy": [float(v) for v in top_cells.mean(0)] if len(top_cells) else
                        [float(head[0]), float(head[1])]})
    return plushes, rejected, {"table_z_mm": round(table_z * 1000, 1)}


def footprint(plush, margin=0.0):
    """Corners (4 x 2, m) of the plush footprint rectangle grown by margin."""
    c, s = math.cos(plush["yaw"]), math.sin(plush["yaw"])
    a, b = plush["size_mm"][0] / 2000 + margin, plush["size_mm"][1] / 2000 + margin
    return np.array([[plush["x"] + c * u - s * v, plush["y"] + s * u + c * v]
                     for u, v in ((a, b), (-a, b), (-a, -b), (a, -b))])


def inside(plush, x, y, margin=0.0) -> bool:
    c, s = math.cos(plush["yaw"]), math.sin(plush["yaw"])
    dx, dy = x - plush["x"], y - plush["y"]
    return abs(c * dx + s * dy) <= plush["size_mm"][0] / 2000 + margin and \
        abs(-s * dx + c * dy) <= plush["size_mm"][1] / 2000 + margin


def away_from_arm(points, segments):
    """Mount-frame points farther than each segment's radius from the arm (agentic_sim.real_kinematics.ArmModel.segments)."""
    keep = np.ones(len(points), bool)
    for a, b, r in segments:
        ab = b - a
        s = np.clip((points - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        keep &= np.linalg.norm(points - (a + s[:, None] * ab), axis=1) > r
    return points[keep]


ARM_ABOVE_M = 0.05              # block tops are 26-45 mm over the table


def arm_mask(depth_m, cam, segments, rings=8, grow_px=5):
    """Colour-image pixels whose depth point lies on the arm (within a segment's radius; grown by grow_px for the
    edges). Only the arm itself: a block on the table behind the raised arm in the image stays visible (12/01: masking
    the arm's whole image area hid beige P1 / P2 from the start pose and a placed block went unverified)."""
    h, w = depth_m.shape[:2]
    area = np.zeros((h, w), np.uint8)
    for a, b, r in segments:                       # where the arm can be in the image: its cylinders projected
        ab = b - a
        n = ab / (np.linalg.norm(ab) or 1.0)
        u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        ring = [r * (math.cos(t) * u + math.sin(t) * v) for t in np.linspace(0, 2 * math.pi, rings, endpoint=False)]
        pts = [c + d for c in (a - n * r, b + n * r) for d in ring]
        hull = cv2.convexHull(np.asarray(cam.project(pts), float).astype(np.int32))
        cv2.fillConvexPoly(area, hull, 1)
    vv, uu = np.nonzero(area & (depth_m > 0.15))
    mask = np.zeros((h, w), np.uint8)
    if len(vv):
        pts = cam.points(np.stack([uu, vv], 1), depth_m[vv, uu])
        on = np.zeros(len(pts), bool)
        for a, b, r in segments:
            ab = b - a
            s = np.clip((pts - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
            on |= np.linalg.norm(pts - (a + s[:, None] * ab), axis=1) <= r
        mask[vv[on], uu[on]] = 1
        if grow_px:
            mask = cv2.dilate(mask, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8)) & area
    # never a block's pixels: the grown edge stops at ARM_ABOVE_M over the table (12/01: P1 sat 1-9 mm from the
    # arm's sight line at the start pose and the grown mask clipped the placed block, which then went unverified)
    return mask.astype(bool) & ~(np.nan_to_num(cam.height_map(depth_m), nan=1.0) < ARM_ABOVE_M)


TAN_TOP = 0.4                  # share of the dog's tan at the top (sitting 0.87-1.00, the tram's end on top 0-0.02)
SIDE_MAX_MM = 70.0             # on its side 63-65 mm (12/01); tilted at random 77-91
# Below this height the plush is tilted whatever its top shows; from here up the colour at the top decides. Sitting
# reads ~95 mm in the lab (rigid tram floor). 12/08 finals venue (black cloth, warm light): a sitting plush read
# 84.2-87.3 mm with the dog's tan on top (0.91-1.00) and was taken for tilted at 88 (all 6 plush misses there were the
# tilted grasp on a sitting plush); the tilted ones read 80.5-80.6 with no tan on top. 83 (the default since 12/11):
# the lab's 72 plush frames of 12/07 keep every judgement (tilted 85-89 mm, tan on top <= 0.02) and the venue's are
# all right. D455_SITTING_MIN_MM overrides it.
SITTING_MIN_MM = float(os.environ.get("D455_SITTING_MIN_MM", 83.0))


def rest_state(head_xy, z_top, height_mm, bgr, cam, half_px=7) -> str:
    """How the plush rests: "side" (on its side, ~64 mm high), "sitting" (upright, the dog's head on top, ~95 mm) or
    "tilted" (the dog's head on the floor, the tram leaning up on an end, ~84-91 mm, the tram's end on top). The height alone cannot tell sitting from tilted
    (12/01: 95 vs 84-91 mm); the colour at the top does (tan head vs green / grey tram). Sitting is always ~95 mm (the
    tram floor is rigid), so below SITTING_MIN_MM it is tilted whatever the top shows (12/01 evening: tilted at random
    measured 77-80 mm and showed some tan at the top: taken for sitting)."""
    if height_mm < SIDE_MAX_MM:
        return "side"
    if height_mm < SITTING_MIN_MM:
        return "tilted"
    u, v = (int(round(c)) for c in cam.project([[head_xy[0], head_xy[1], z_top]])[0])
    h, w = bgr.shape[:2]
    patch = bgr[max(v - half_px, 0):min(v + half_px + 1, h), max(u - half_px, 0):min(u + half_px + 1, w)]
    if patch.size == 0:
        return "sitting"
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    tan = float(np.mean((hsv[:, 0] >= 5) & (hsv[:, 0] <= 25) & (hsv[:, 1] >= 40)))
    return "sitting" if tan >= TAN_TOP else "tilted"


def drop_blocks_on(blocks, plushes, margin=0.012):
    """Block detections that are really parts of a plush (tram edges, paws) removed."""
    return [b for b in blocks if not any(inside(p, b["x"], b["y"], margin) for p in plushes)]


def image_mask(shape, cam, plushes, margin=0.015):
    """Colour-image pixels covered by the plushes (footprint from the table up to their top): left out of the block
    detector's tray-occlusion check."""
    mask = np.zeros(shape[:2], np.uint8)
    for p in plushes:
        fp = footprint(p, margin)
        pts = [[x, y, z] for x, y in fp for z in (0.0, p["z_top"])]
        hull = cv2.convexHull(cam.project(pts).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def tray_of(plush, cam, quads):
    """Which tray quad (image polygons) the plush centre falls in, or None (on the table)."""
    u, v = cam.project([[plush["x"], plush["y"], 0.0]])[0]
    for tray, quad in (quads or {}).items():
        if cv2.pointPolygonTest(np.asarray(quad, np.float32), (float(u), float(v)), False) >= 0:
            return tray
    return None


def draw(img, cam, plushes, pan_xy=None):
    """Outline, head dot and a label (resting state, height, centre) for each plush on a colour image (in place);
    with pan_xy also a red cross where the program grasp would close and, on its side, the part it takes."""
    for p in plushes:
        base = cam.project([[x, y, 0.0] for x, y in footprint(p)]).astype(np.int32)
        roof = cam.project([[x, y, min(p["z_top"], BODY_M)] for x, y in footprint(p)]).astype(np.int32)
        cv2.polylines(img, [base], True, (60, 110, 30), 1, cv2.LINE_AA)
        cv2.polylines(img, [roof], True, (80, 200, 255), 2, cv2.LINE_AA)
        hu, hv = cam.project([[*p["head"], p["z_top"]]])[0]
        cv2.circle(img, (int(hu), int(hv)), 5, (90, 150, 200), -1, cv2.LINE_AA)
        c = roof.mean(0).astype(int)
        state = p.get("state") or ("sitting" if p["upright"] else "side")
        label = f"plush {state} h{p['height_mm']:.0f} x{p['x'] * 1000:.0f} y{p['y'] * 1000:.0f}"
        if pan_xy is not None:      # where the program grasp would close (the part it takes when on its side)
            plan = grasp_plan(p, pan_xy)
            gu, gv = cam.project([plan["xyz"]])[0]
            cv2.drawMarker(img, (int(gu), int(gv)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            if plan.get("part"):
                label += f" -> {plan['part']}"
        cv2.putText(img, label, (int(c[0]) - 60, int(c[1]) - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, label, (int(c[0]) - 60, int(c[1]) - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 200, 255), 1)
    return img


def scene(bgr, depth_m, cam, quads=None, arm=None):
    """Blocks and plushes in one aligned frame: the plush first (heights), then the block detector without the
    plush's pixels. Returns (blocks, plushes, rejected, info) like agentic_sim.real_d455.detect, plus info["plush"].
    arm: the arm's segments when it is in the view (a look from the start pose): its points are not a plush and its
    pixels are not a hand over the trays (11/30: the raised arm was taken for a plush and the blocks near it lost)."""
    from agentic_sim.real_d455 import correct_depth, detect as detect_blocks
    depth_m, _ = correct_depth(depth_m, cam, quads)     # the D455 depth drift taken off against the table
    points = mount_points(depth_m, cam)
    if arm:
        points = away_from_arm(points, arm)
    plushes, plush_rejected, plush_info = detect(points)
    for p in plushes:
        p["tray"] = tray_of(p, cam, quads)
        p["state"] = rest_state(p["head"], p["z_top"], p["height_mm"], bgr, cam)
        if p["state"] in ("side", "tilted"):     # tilted too (p4: the window band gives the tilted grasp direction)
            p["parts"] = side_parts(p, bgr, cam)
            p["tram_yaw"] = tram_axis(p, bgr, cam)
    mask = image_mask(bgr.shape, cam, plushes) if plushes else None
    if arm:
        mask = arm_mask(depth_m, cam, arm) | (mask if mask is not None else False)
    blocks, rejected, info = detect_blocks(bgr, depth_m, cam, quads, ignore=mask)
    return drop_blocks_on(blocks, plushes), plushes, rejected, info | {"plush": plush_info | {
        "rejected": plush_rejected}}


TRAY_FLOOR_M = 0.005           # beige tray floor above the table
RELEASE_M = 0.010              # bottom above the floor when the gripper opens
CLEAR_M = 0.083                # carried: bottom >= 6 cm over the beige rim (~23 mm)


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def slot(cam, quads):
    """The plush's place in the beige tray (P0, configs/real_plush.json): ((x, y) mount m, tray x-axis yaw)."""
    from agentic_sim.real_place import beige_slots
    return beige_slots(cam, quads, [config()["slot_beige_mm"]])[0]


def place_heights(grasp_z: float) -> dict:
    """plan_place heights for a plush taken with the grasp centre grasp_z (m) above the table: released with its
    bottom RELEASE_M over the tray floor, carried with its bottom CLEAR_M over the table."""
    from agentic_sim.real_place import CARRY_Z
    return {"place_z": grasp_z + TRAY_FLOOR_M + RELEASE_M, "carry_z": max(CARRY_Z, grasp_z + CLEAR_M)}


# Grasp centre (agentic_sim.real_kinematics.ArmModel.ee, configs/teleop.yaml ee_offset_in_gripper_link x 6.9 mm) to the
# fixed finger's inner face (-7.9 mm in the gripper link): the fixed finger is this far on the base side of the centre.
CENTRE_TO_FIXED_M = 0.0148


def grasp_params() -> dict:
    """The program grasp parameters (configs/real_plush.json "grasp"; version names a refinement round).
    PLUSH_GRASP=<json>: a proposal tried on the real arm instead (its "grasp", or the object itself), measured with
    LABEL=<its version>."""
    alt = os.environ.get("PLUSH_GRASP")
    g = json.loads(Path(alt).read_text(encoding="utf-8")) if alt else config()["grasp"]
    return {k: v for k, v in g.get("grasp", g).items() if not k.startswith("_")}


def side_parts(plush, bgr, cam) -> dict:
    """The plush on its side: colour centroids (mount m, on the table plane at 40 mm) of the tram (green) and the dog
    (tan) inside its footprint, and the part nearer the arm. 12/01 demonstrations: the operator took the dog unless
    it lay more than side_near_margin_mm farther from the base than the tram (7 of 8)."""
    fp = footprint(plush, 0.01)
    poly = cam.project(np.c_[fp, np.full(4, 0.03)]).astype(np.int32)
    inside = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, cv2.convexHull(poly), 1)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = {"tram": (inside > 0) & (hsv[..., 0] >= 45) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 60),
             "dog": (inside > 0) & (hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 50)}
    parts = {}
    for name, m in masks.items():
        vv, uu = np.nonzero(m)
        if len(uu) >= 30:
            parts[name] = [float(v) for v in cam.on_plane(np.array([[uu.mean(), vv.mean()]]), 0.04)[0][:2]]
    return parts


def tram_axis(plush, bgr, cam) -> float | None:
    """The tram's long axis (rad, mod pi) on the table from its green pixels (principal direction), or None."""
    fp = footprint(plush, 0.01)
    inside = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, cv2.convexHull(cam.project(np.c_[fp, np.full(4, 0.03)]).astype(np.int32)), 1)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    vv, uu = np.nonzero((inside > 0) & (hsv[..., 0] >= 45) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 60))
    if len(uu) < 30:
        return None
    xy = cam.on_plane(np.stack([uu, vv], 1).astype(float), 0.04)[:, :2]
    w, vec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
    a = vec[:, int(np.argmax(w))]
    return math.atan2(a[1], a[0]) % math.pi


def grasp_plan(plush, pan_xy, params=None) -> dict:
    """Program grasp of the plush by its resting state (plush["state"], rest_state; params["states"] per state, the
    rest of params shared). sitting / tilted: from above across the highest part (the dog's head / the tram's top
    end; geometry of tools/sim_plush_grasp.py "head"), opening direction radial from the base, the fixed finger
    fixed_clear_mm outside it on the base side. side: across the part nearer the arm (side_parts; the footprint
    centre without colour), its centre side_z_mm over the table. Mount metres; yaw = finger opening direction."""
    base = grasp_params() if params is None else params
    state = plush.get("state") or ("sitting" if plush.get("upright", True) else "side")
    p = base | (base.get("states") or {}).get(state, {})
    top = float(plush["z_top"])
    if state == "side":
        parts = plush.get("parts") or {}
        near = None
        if "dog" in parts and "tram" in parts:
            rd = math.hypot(parts["dog"][0] - pan_xy[0], parts["dog"][1] - pan_xy[1])
            rt = math.hypot(parts["tram"][0] - pan_xy[0], parts["tram"][1] - pan_xy[1])
            near = "dog" if rd - rt < p.get("side_near_margin_mm", 25.0) / 1000 else "tram"
        else:
            near = next(iter(parts), None)
        ref = np.asarray(parts[near] if near else (plush["x"], plush["y"]), float)
        table = top - float(plush["height_mm"]) / 1000
        z = table + (p.get("side_z_mm") or {}).get(near or "dog", 40.0) / 1000
        size = (p.get("part_size_mm") or {}).get(near or "dog") if isinstance(p.get("part_size_mm"), dict) else None
        part_yaw = plush.get("tram_yaw") if near == "tram" else None
    else:
        near = None
        ref = np.asarray((plush.get("top_xy") if state == "tilted" and p.get("part_size_mm") else None)
                         or plush.get("head") or (plush["x"], plush["y"]), float)
        z = top - p["below_top_mm"] / 1000
        size = p.get("part_size_mm") if not isinstance(p.get("part_size_mm"), dict) else None
        part_yaw = plush.get("top_yaw")                  # tilted: the outline of the tram's top end
    r = math.atan2(ref[1] - pan_xy[1], ref[0] - pan_xy[0])
    lean_grip = p.get("lean_grip") if state == "tilted" else None
    if lean_grip:
        # The tram leans head-down: its top end lies off the footprint centre in the lean direction. The top outline
        # itself is near square on the D455 (12/01: 52-60 x 48-56 mm, its axis a grid direction; 12/02: three misses
        # with the jaw ~90 deg off), so the direction comes from the centre -> top. "across" closes over the tram's
        # width (its side walls stay vertical), "along" over the slanted roof / underside; lean_back_mm moves the
        # grasp from the top corner back towards the middle of the tram's cross-section.
        top_xy = np.asarray(plush.get("top_xy") or plush.get("head") or (plush["x"], plush["y"]), float)
        lean = top_xy - np.array([plush["x"], plush["y"]])
        if np.linalg.norm(lean) < 0.005:
            lean = np.array([math.cos(plush["yaw"]), math.sin(plush["yaw"])])
        lean = lean / np.linalg.norm(lean)
        if lean_grip == "band" and plush.get("tram_yaw") is not None:
            # p4 (12/03 real p3 0/3: the dog up, the toy tipped back about the tram's long axis): the centre -> top
            # was 8-14 mm, too short for a direction, and the jaw closed along the toy. The green window band runs
            # along the tram, so the jaws open along it, across the top like sitting; the lean (for lean_back_mm)
            # is across the band, on the measured lean's side. A tram leaning head down (no real case) is worse
            # with it (MuJoCo 42 vs 97 of 225): there the band lies along the lean.
            band = np.array([-math.sin(plush["tram_yaw"]), math.cos(plush["tram_yaw"])])
            lean = band if band @ lean >= 0 else -band
        ref = top_xy - lean * p.get("lean_back_mm", 0.0) / 1000
        r0 = math.atan2(ref[1] - pan_xy[1], ref[0] - pan_xy[0])
        a = math.atan2(lean[1], lean[0]) + (0.0 if lean_grip == "along" else math.pi / 2)
        r = min((a, a + math.pi), key=lambda c: abs((c - r0 + math.pi) % (2 * math.pi) - math.pi))
        size, part_yaw = [2 * p.get("lean_half_mm", 30.0)] * 2, None
    if size and part_yaw is not None and p.get("open_across") == "short":
        # the fingers close across the part's short side (a box gripped across a diagonal needs more than the jaw
        # opens): of the two directions, the one nearer radial (the smaller wrist turn, fixed finger base side)
        a = part_yaw + math.pi / 2
        r = min((a, a + math.pi), key=lambda c: abs((c - r + math.pi) % (2 * math.pi) - math.pi))
        size = [max(size), min(size)]
        part_yaw = r - math.pi / 2                        # so the half width below is the short half
    u, t = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
    if size:   # the part's half width along the opening direction: the fixed finger fixed_clear_mm outside it
        d = r - (part_yaw if part_yaw is not None else r)
        half = abs(size[0] / 2 * math.cos(d)) + abs(size[1] / 2 * math.sin(d)) if part_yaw is not None \
            else max(size) / 2
        shift = (half + p["fixed_clear_mm"]) / 1000 - CENTRE_TO_FIXED_M
        gaps = p.get("open_gap_mm")      # [[pct, gap mm]]: the opening that leaves open_margin_mm past the part
        if gaps:
            need = 2 * half + p["fixed_clear_mm"] + p.get("open_margin_mm", 6.0)
            pct, gap = zip(*gaps)
            p = p | {"open_pct": float(min(max(np.interp(need, gap, pct), p["open_pct"]), max(pct)))}
    elif state == "side":   # p1: the grasp centre on the part (the soft toy gives way to the fixed finger)
        shift = 0.0
    else:
        shift = (p["head_radius_mm"] + p["fixed_clear_mm"]) / 1000 - CENTRE_TO_FIXED_M
    xy = ref - u * shift + u * p["radial_mm"] / 1000 + t * p["tangential_mm"] / 1000
    return {"xyz": [float(xy[0]), float(xy[1]), z], "yaw": r, "hover_z": top + p["hover_above_top_mm"] / 1000,
            "lift_z": z + p["lift_mm"] / 1000, "open_pct": p["open_pct"], "close_pct": p["close_pct"],
            "held_pct": p["held_pct"], "head": [float(ref[0]), float(ref[1])], "state": state, "part": near,
            "version": p.get("version", "")}


def delivered(plushes, slot_xy, verify_m=None) -> dict | None:
    """The plush seen in the beige tray within verify_mm of P0 (closest), or None."""
    verify_m = verify_m if verify_m is not None else config()["verify_mm"] / 1000
    near = [p for p in plushes if p.get("tray") == "beige"
            and math.hypot(p["x"] - slot_xy[0], p["y"] - slot_xy[1]) <= verify_m]
    return min(near, key=lambda p: math.hypot(p["x"] - slot_xy[0], p["y"] - slot_xy[1])) if near else None
