"""Programmed follower moves shared by the finals reach tool and the park collection: IK with the gravity-sag
correction, gripper waits, and carrying a held block into a beige slot.

Used by tools/finals_reach.py (program grasp / place) and agentic_sim.real_grasp (park rounds: the operator
demonstrates park -> grasp -> stable lift, presses c, and the program places the block; the demonstration ends at the
lift, the part ACT learns). Joint readings are LeRobot degrees; positions are the right follower's mount frame (m).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EDGE_M = 0.0295
HOVER_M = 0.045      # grasp centre above the block centre while hovering (fingertips ~3 cm over the top)
GRASP_M = 0.015      # grasp centre above the block centre when lowered (11/26 aims: command top + 20..30 mm grasps)
TILT = {"above": 30.0, "hover": 15.0, "grasp": 8.0, "place": 25.0}   # max gripper tilt from vertical per phase
FAR_TILT = 30.0      # fallback tilt when the phase limit has no IK solution
SAFE_Z = 0.05        # lowest grasp-centre height along a move between start pose and hover
OPEN_PCT, CLOSED_PCT = 40.0, 8.0
HELD_PCT = 12.0      # gripper reading above this after closing: a block is between the jaws (held ~16.5 %)
PLACE_Z = 0.026      # grasp centre (= block centre) height when releasing in the beige tray (bottom ~6 mm above floor)
CARRY_Z = 0.11       # grasp-centre height while carrying a block between trays (block bottom ~6 cm over the rims)
GRIP_MIN_S, GRIP_STILL_S, GRIP_STILL_PCT, GRIP_MAX_S = 0.4, 0.3, 0.6, 2.5   # gripper wait: stopped = < 0.6 % in 0.3 s
# Beige slots, tray-local mm: one set for demonstrations and programmed placing (configs/real_slots.json).
SLOTS_MM = json.loads((ROOT / "configs/real_slots.json").read_text(encoding="utf-8"))["beige"]
DEFAULT_CORR = "21,-1.3,20"
PROGRAM_SPEED = 75.0  # deg/s body cap for programmed place in the park rounds (11/27 demos: 29-50 median, 61-85 peak)
# A tilted gripper's open fingers reach below the grasp centre on the low side (11/26: far blocks touched the table):
# grasp / place heights rise by TILT_RAISE_M * sin(tilt). 30 mm ~ half the open finger span plus the jaw edge.
TILT_RAISE_M = 0.030


def make_corr(spec=DEFAULT_CORR):
    """"radial mm, rotation deg, z mm" -> corr_at(xyz): command minus target (gravity sag), mount m."""
    radial_c, tangent_c, z_c = (float(c) for c in spec.split(","))

    def corr_at(xyz):
        x, y = float(xyz[0]), float(xyz[1])
        r = math.hypot(x, y) or 1.0
        u, v = np.array([x, y]) / r, np.array([-y, x]) / r
        xy = u * radial_c / 1000 + v * r * math.radians(tangent_c)
        return np.array([xy[0], xy[1], z_c / 1000])
    return corr_at


def beige_slots(cam, quads, slots_mm=None):
    """Beige slots (default P1-P4; or other tray-local mm points, e.g. the plush's P0) in the mount frame and the
    tray's x axis direction (rad), from the tray corners."""
    import cv2
    from agentic_sim.real_locate import tray_homography
    quad = np.asarray(quads["beige"], np.float32)
    Hinv = np.linalg.inv(tray_homography(quad, "beige"))
    pts = cv2.perspectiveTransform(np.asarray(SLOTS_MM if slots_mm is None else slots_mm, np.float32).reshape(-1, 1, 2),
                                   Hinv).reshape(-1, 2)
    xy = cam.on_plane(pts, 0.023)[:, :2]
    c = cam.on_plane(quad, 0.023)[:, :2]
    yaw = math.atan2(c[1, 1] - c[0, 1], c[1, 0] - c[0, 0])
    return [(p, yaw) for p in xy]


def camera_from_pose(path):
    from agentic_sim.real_d455 import Camera
    pose = json.loads(Path(path).read_text(encoding="utf-8"))
    K = pose.get("intrinsics_640x480") or pose["intrinsics"]
    return Camera(K, pose["mount_from_color"]["R"], pose["mount_from_color"]["t"])


class Placer:
    """IK moves of the follower through an agentic_sim.real_route Driver (Esc pauses like any playback)."""

    def __init__(self, driver, model, corr_at, on_move=None, speed=None):
        """speed: body-joint cap (deg/s) for these moves; None keeps the driver's play_speed."""
        self.driver, self.model, self.corr_at, self.on_move, self.speed = driver, model, corr_at, on_move, speed

    def pose_for(self, xyz, yaw, seed, phase, grip, exact_yaw=False):
        """Joint target for the grasp centre at xyz (corrected for sag). The IK tilts only as much as the reach
        needs; for the low phases (grasp, place) the height then rises by TILT_RAISE_M * sin(tilt) so the low
        finger clears the table. self.last_tilt / self.last_raise report what was used. yaw is a block yaw (the
        fingers squared with it, within 45 deg of radial) unless exact_yaw: then the finger-opening direction itself
        (the plush: a tram is not square)."""
        xyz = np.asarray(xyz, float)
        self.last_tilt, self.last_raise = 0.0, 0.0
        reading, info = self._solve(xyz, yaw, seed, phase, exact_yaw)
        if reading is not None and phase in ("grasp", "place"):
            tilt = float(info.get("tilt_deg", 0.0))
            if tilt > 3.0:
                raise_m = TILT_RAISE_M * math.sin(math.radians(tilt))
                lifted, info2 = self._solve(xyz + [0, 0, raise_m], yaw, reading, phase, exact_yaw)
                if lifted is not None:
                    reading, info = lifted, info2
                    self.last_raise = raise_m
            self.last_tilt = float(info.get("tilt_deg", 0.0))
        return None if reading is None else reading | {"gripper": float(grip)}

    def _solve(self, xyz, yaw, seed, phase, exact_yaw=False):
        for tilt in (TILT[phase], FAR_TILT):   # far blocks (r > ~0.30 m) need the gripper tilted more
            solve = self.model.solve_yaw if exact_yaw else self.model.hover
            reading, info = solve(xyz + self.corr_at(xyz), yaw, seed, tilt)
            if reading is not None:
                return reading, info
        return None, {}

    def path_ok(self, a, b, min_z=SAFE_Z):
        for s in np.linspace(0, 1, 15):
            if self.model.ee({j: a[j] + (b[j] - a[j]) * s for j in a})[2] < min_z - 1e-3:
                return False
        return True

    def move(self, points, label):
        from agentic_sim.real_route import LAG_PER_SPEED, Track, follow
        d = self.driver
        saved = d.play_speed, d.lag_per_speed
        d.play_speed = self.speed or d.play_speed
        d.lag_per_speed = LAG_PER_SPEED
        try:
            follow(d, Track([dict(d.target), *points], [0.0] * len(points)), (label[0], label[1]))
        finally:
            d.play_speed, d.lag_per_speed = saved
        if self.on_move:
            self.on_move()

    def set_grip(self, pct, label):
        """Move the gripper and hold until it has stopped (closed on a block or fully open). Driver.settle only
        watches the body joints: 11/26 the arm lifted while the gripper still read ~30 % and dropped blocks."""
        from agentic_sim.real_route import Paused
        d = self.driver
        self.move([dict(d.target) | {"gripper": pct}], ("夾爪", label))
        began, seen = d.clock(), []
        while True:
            t = d.clock()
            if d.stop_requested():
                d.hold("operator stop")
                raise Paused("操作者暫停")
            _, actual, _ = d.send(d.target)
            g = float(actual["gripper"])
            seen = [(ts, v) for ts, v in seen + [(t, g)] if t - ts <= GRIP_STILL_S * 1e9]
            settled = t - began >= GRIP_MIN_S * 1e9 and t - seen[0][0] >= GRIP_STILL_S * 0.9e9 and \
                max(v for _, v in seen) - min(v for _, v in seen) < GRIP_STILL_PCT
            if settled or t - began >= GRIP_MAX_S * 1e9:
                return g
            d.tick(t)

    def carry_and_place(self, xy, tray_yaw, held_yaw, label, grip):
        """Holding a block: straight up to the carry height, across on Cartesian waypoints (a joint-space move
        between the trays dips and caught the beige rim on 11/26), down into the slot, open, rise over the slot.
        Returns an error string (nothing moved) or None."""
        plan = self.plan_place(xy, tray_yaw, held_yaw, grip, self.driver.target)
        if isinstance(plan, str):
            return plan
        self.execute_place(plan, label)
        return None

    def execute_place(self, plan, label):
        path, over, low = plan
        self.move(path + [over, low], ("方塊上方", label))
        self.set_grip(OPEN_PCT, "張開")
        self.move([over | {"gripper": OPEN_PCT}], ("格位", "格位上方"))

    def plan_place(self, xy, tray_yaw, held_yaw, grip, current, place_z=PLACE_Z, carry_z=CARRY_Z):
        """IK only (no motion, no bus access; safe in a thread): (path, over, low) from the current command, or an
        error string. place_z / carry_z: grasp-centre heights at the release and while carrying (a block's defaults;
        the plush is held higher above its bottom, agentic_sim.real_plush.place_heights)."""
        xy = np.asarray(xy, float)
        top = np.array([xy[0], xy[1], place_z + HOVER_M])
        here = self.model.ee(current)
        here = here - self.corr_at(here)
        path, seed = [], dict(current)
        for k, s_ in enumerate(np.linspace(0, 1, 6)):
            p_xy = here[:2] + (xy - here[:2]) * s_
            p = None
            for z in (carry_z, carry_z - 0.015, carry_z - 0.03, max(carry_z - 0.045, here[2])):   # far: start lower
                p = self.pose_for([p_xy[0], p_xy[1], z], tray_yaw if k == 5 else held_yaw, seed, "above", grip)
                if p is not None:
                    break
            if p is None:
                return f"搬運路徑第 {k + 1} 點 IK 無解，不移動。"
            path.append(p)
            seed = p
        over = self.pose_for(top, tray_yaw, seed, "place", grip)
        low = self.pose_for([xy[0], xy[1], place_z], tray_yaw, over or seed, "place", grip)
        if over is None or low is None:
            return "格位 IK 無解，不移動。"
        return path, over, low


def hold_while(driver, fn):
    """Run fn (IK planning, leader bus writes) in a thread while the follower keeps sending its current command, so
    an episode recorder on driver.on_send sees no gap (control rows every period). Returns fn's result."""
    import threading
    out = {}

    def work():
        try:
            out["value"] = fn()
        except BaseException as error:  # noqa: BLE001 - re-raised in the caller's thread
            out["error"] = error
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while thread.is_alive():
        began = driver.clock()
        driver.send(driver.target)
        driver.tick(began)
    thread.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")
