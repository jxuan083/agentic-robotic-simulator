"""What the real-arm skills need from the arm, and a simulated table to test the whole chat -> executor -> arm flow
without hardware (tools/real_task_server.py --fake).

Arm (duck-typed; agentic_sim.real_task.real_arm.RealArm on the follower):
  scan()                       -> (blocks, clear, reason): D455 at park or the start pose; blocks = [{color, tray, x, y, z_top, yaw}] (m)
  pick(block, phase)           -> (held: bool, info): park -> start -> grasp -> lift; a miss ends back at park
  place(xy, phase)             -> error str or None: holding -> slot -> open -> rise -> start -> park
  home(open_gripper=True)      -> to park (gripper opened when the hand is empty)
  at_park() / at_start() / ee() / gripper_open() / reachable(xy) / home_xyz / pan_xy / slots / plush_slot / plush_method
The plush toy is a block of colour "plush" in the pink tray (11/28; on the table also counts as storage): pick takes it
by plush_method ("program": the grasp across the head, default; "act": its ACT policy), place puts it at plush_slot
(beige P0).
  pause() / resume()           operator pause from the chat page (the arm holds)
phase(name) reports progress inside a routine.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

EDGE_M = 0.0295
# 11/25 rig, mount frame (m): pink tray and the beige slots P1-P4 (agentic_sim.real_place.beige_slots, 11/26)
FAKE_PINK = ((0.15, 0.06), (0.45, 0.27))
FAKE_BEIGE = ((0.14, -0.27), (0.48, -0.01))
FAKE_SLOTS = [(0.210, -0.065), (0.210, -0.120), (0.265, -0.065), (0.265, -0.120)]
FAKE_PLUSH_SLOT = (0.215, -0.197)
FAKE_PLUSH_AT = (0.215, 0.13)    # the near-right corner of the pink tray (configs/scenes/lab_20261128_plush.yaml)
FAKE_HOME = (0.08, 0.0, 0.20)
REACH_M = 0.35        # the competition arm reaches 294-345 mm (12/01); the test tables put blocks out to ~0.34


def _inside(box, x, y):
    (x0, y0), (x1, y1) = box
    return x0 <= x <= x1 and y0 <= y <= y1


class FakeArm:
    """A table with blocks; motions take `seconds` each. pick() misses blocks listed in `misses` (colour, once)."""

    def __init__(self, blocks, seconds: float = 0.05, misses=(), slots=FAKE_SLOTS):
        self.blocks = [dict(b) for b in blocks]     # {color, x, y, yaw}; tray from the position
        self.seconds = seconds
        self.misses = list(misses)
        self.slots = [tuple(s) for s in slots]
        self.plush_slot = FAKE_PLUSH_SLOT
        self.plush_method = "program"
        self.home_xyz = np.array(FAKE_HOME, float)
        self.pan_xy = (0.0, 0.0)
        self.held = None
        self.where = "park"
        self.gripper = "open"
        self.log: list = []
        self.over = None                # tests: something over the trays ({"tray", "xy", "height_mm"}): looks unclear
        self.last_over = self.ignore_over = None
        self._paused = threading.Event()
        self._lock = threading.Lock()

    # ---- operator side (tests, tools/real_task_server.py fake_scene) -----------------------------
    def remove(self, color: str, tray: str = "pink"):
        with self._lock:
            for b in self.blocks:
                if b["color"] == color and self._tray(b) == tray:
                    self.blocks.remove(b)
                    return b
        return None

    def add(self, color: str, xy, yaw: float = 0.0):
        with self._lock:
            self.blocks.append({"color": color, "x": float(xy[0]), "y": float(xy[1]), "yaw": yaw})

    def pause(self):
        self._paused.set()

    def resume(self):
        self._paused.clear()

    # ---- arm interface -------------------------------------------------------------------------------
    def _tray(self, b):
        return "pink" if _inside(FAKE_PINK, b["x"], b["y"]) else "beige" if _inside(FAKE_BEIGE, b["x"], b["y"]) else None

    def _move(self, where, phase=None, label=None):
        if phase and label:
            phase(label)
        while self._paused.is_set():
            time.sleep(0.01)
        time.sleep(self.seconds)
        self.where = where
        self.log.append(where)

    def scan(self):
        if self.where not in ("park", "start"):      # the D455 sees both trays from park and the start pose
            raise RuntimeError("scan away from park / the start pose")
        with self._lock:
            out = [{"color": b["color"], "tray": self._tray(b), "x": b["x"], "y": b["y"], "z_top": EDGE_M,
                    "yaw": b.get("yaw", 0.0)} for b in self.blocks]
        o, ign = self.over, self.ignore_over
        blocked = o is not None and not (ign and math.hypot(o["xy"][0] - ign["xy"][0], o["xy"][1] - ign["xy"][1]) < 0.04)
        self.last_over = o
        return out, not blocked, ("托盤上方有手或手臂" if blocked else "")

    def pick(self, block, phase=None):
        self._move("start", phase, "approach")
        with self._lock:
            near = [b for b in self.blocks if b["color"] == block["color"]
                    and (self._tray(b) == "pink" or b["color"] == "plush" and self._tray(b) is None)
                    and math.hypot(b["x"] - block["x"], b["y"] - block["y"]) < 0.02]
        self._move("grasp", phase, "descend")
        self.gripper = "closed"
        if not near or block["color"] in self.misses:
            if block["color"] in self.misses:
                self.misses.remove(block["color"])
            self.gripper = "open"
            self._move("start", phase, "retreat")
            return False, {"reason": "missed"}
        with self._lock:
            self.blocks.remove(near[0])
        self.held = near[0]
        self._move("lift", phase, "lift")
        return True, {"gripper_pct": 17.0}

    def place(self, xy, phase=None):
        if self.held is None:
            return "nothing in the gripper"
        self._move("slot", phase, "transport")
        with self._lock:
            self.blocks.append(dict(self.held, x=float(xy[0]) + 0.003, y=float(xy[1]) - 0.002))
        self.held = None
        self.gripper = "open"
        self._move("start", phase, "retreat")        # stays at the start pose between blocks (RealArm.rest)
        return None

    def home(self, open_gripper=True, phase=None):
        if open_gripper:
            self.held = None
            self.gripper = "open"
        self._move("park", phase, "home")

    def jog_begin(self):
        self._move("start", None, "jog")
        return np.array([0.25, 0.0, 0.10]), 0.0, self.gripper == "open"

    def jog_move(self, xyz, yaw):
        if math.hypot(xyz[0] - self.pan_xy[0], xyz[1] - self.pan_xy[1]) > REACH_M:
            return "這個位置手臂到不了（IK 無解，或夾爪要傾斜太多），沒有移動。"
        time.sleep(self.seconds)
        self.where = "jog"
        return None

    def jog_stream(self, xyz, yaw):
        if math.hypot(xyz[0] - self.pan_xy[0], xyz[1] - self.pan_xy[1]) > REACH_M:
            return "這個位置手臂到不了，停住。"
        self.where = "jog"
        return None

    def jog_grip(self, open_):
        self.gripper = "open" if open_ else "closed"
        return 40.0 if open_ else 8.0

    def jog_end(self):
        self.home()

    def rest(self, open_gripper=True, phase=None):
        if self.where not in ("park", "start"):
            self._move("start", phase, "rest")

    def at_start(self) -> bool:
        return self.where == "start"

    def at_park(self) -> bool:
        return self.where == "park"

    def ee(self):
        return self.home_xyz.copy() if self.where == "park" else np.array([0.25, 0.0, 0.10])

    def gripper_open(self) -> bool:
        return self.gripper == "open"

    def reachable(self, xy) -> bool:
        return math.hypot(xy[0] - self.pan_xy[0], xy[1] - self.pan_xy[1]) <= REACH_M

    def layout(self) -> dict:
        """The simulated table's trays, slots and reach for the chat page's map (same shape as RealArm.layout)."""
        rect = lambda x0, x1, y0, y1: [[x1, y0], [x1, y1], [x0, y1], [x0, y0]]   # noqa: E731
        # the registered outer sizes (pink 305 x 230, beige 365 x 265 mm), long side forward as in the lab (12/02)
        return {"trays": {"pink": rect(0.110, 0.415, 0.020, 0.250), "beige": rect(0.130, 0.495, -0.285, -0.020)},
                "slots": [{"name": f"P{i + 1}", "xy": list(s)} for i, s in enumerate(self.slots)]
                + [{"name": "P0", "xy": list(self.plush_slot)}],
                "zone": {"phi_deg": [-90.0, 90.0], "r_safe_m": [REACH_M, REACH_M], "r_min_m": 0.12},
                "pan": list(self.pan_xy)}

    def close(self):
        pass
