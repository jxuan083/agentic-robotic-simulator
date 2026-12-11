#!/usr/bin/env python3
"""The real SO-101 behind the simulators' task protocol: the chat page / CLI orders, the task executor decides, the
arm runs the routines that work on the hardware (agentic_sim.real_task).

  tools/lab_day.sh task-server          # lerobot env: follower + D455; this terminal is the operator console
  FAKE=1 tools/lab_day.sh task-server   # simulated table (no hardware): the whole chat flow at the desk
  tools/lab_day.sh chat-web             # model service + chat page (http://127.0.0.1:8765) on --backend real

Per block (S1, the program grasp of tools/finals_reach.py): D455 look (park the first time, then the start pose) ->
grasp (hover, lower, close, wait for the gripper, lift; a miss opens and goes back to the start pose, the executor
looks again and retries once, RETRY_OUT_MM further from the base when the block is still where it was missed) ->
carry into the next free beige slot P1-P4 at 11 cm, open, rise -> start pose -> D455 look (from the start pose,
the arm's own segments left out of the detection) verifies the landing and picks the next block. 11/30 looks from the
start pose without that saw the raised arm as a plush (agentic_sim.real_plush) and lost the blocks near it, so every
look went to park until 12/01 (~8 s per block); a missed block in the beige tray made an occupied
slot look free (placed slots now stay taken for the task).

The plush toy: the program grasp across the dog's head (agentic_sim.real_plush.grasp_plan, configs/real_plush.json
"grasp"), or its ACT policy with --plush-policy; carried to beige P0. Every grasp is logged as a trial
(agentic_sim.grasp_trials, --trial-log / --trial-label) for the success map of tools/grasp_map.py.

Operator console (this terminal): Esc or Ctrl-C pauses the arm where it is while it moves (the menu continues /
reverses); the chat page's pause button does the same and its resume continues. q (while the arm is not moving), the
chat page's park tool or the `shutdown` command ends the server (q twice within 5 s; the loop never waits on a
prompt, so the chat keeps working): the motion under way finishes, no new one starts, then
the arm parks and releases torque (after the support is confirmed). At the finals standby: c, or 「好了，繼續」 in the
chat.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from agentic_sim.config import load  # noqa: E402
from agentic_sim.real_task.session import RealHandler, RealSession  # noqa: E402
from agentic_sim.server.core import SimServer  # noqa: E402

HZ = 30
RETRY_OUT_MM = 10.0     # a retry grasps this much further from the base per earlier miss here (11/27: the misses
RETRY_NEAR_M = 0.03     # closed 15-25 mm short, in front of the block); "here": within this of a missed target
SEEN_KEYS = ("state", "height_mm", "size_mm", "top_size_mm", "top_xy", "yaw", "top_yaw", "head", "parts", "tram_yaw")


IGNORE_OVER_M = 0.04  # a spot the operator called "not a hand": over-tray pixels this close to it do not block a look
PLUSH_OVER_M = 0.10   # PARK_RELOOK: a start-pose occlusion over the beige tray this near the plush seen at park is it
TRAY_MOVED_MM = 15     # a tray corner this far from TRAYS at the start: the task asks before it begins
TRAY_SHAPE_OFF_MM = 30  # a side this much longer / shorter than in TRAYS: the rim fit is off, not the tray moved


def over_reason(info: dict) -> str:
    """Why a look is not clear, said so the operator knows what to move: which tray, where, how high."""
    w = info.get("over_where") or {}
    tray = {"pink": "粉盤", "beige": "米盤"}.get(w.get("tray"), "托盤")
    if not w:
        return "托盤上方有手或手臂"
    x, y = (round(v * 1000) for v in w["xy"])
    return (f"托盤上方有手或手臂（{tray}上方約 ({x}, {y}) mm、高 {w['height_mm']} mm；"
            f"若是倒下或放歪的玩偶，扶正或移到盤中間）")

class ServerTerminal:
    """The operator console plus the chat page's pause: key() reports a pause request as Esc once; a menu shown
    while paused from the page waits for resume and continues (g / c / t / r) without a key press."""

    CONTINUE = ("g", "c", "t", "r", "s")

    def __init__(self, term):
        self.term = term
        self.page_pause = threading.Event()
        self._esc_due = False

    def pause(self):
        self.page_pause.set()
        self._esc_due = True

    def resume(self):
        self.page_pause.clear()

    def key(self, wait=0.0):
        if self._esc_due:
            self._esc_due = False
            return "esc"
        return self.term.key(wait)

    def choose(self, prompt, options):
        if self.page_pause.is_set() or self._esc_due:
            self.say(f"{prompt}\n（聊天頁暫停中：按「繼續」後自動繼續；或在這裡選）")
            while self.page_pause.is_set():
                key = self.term.key(0.2)
                if key in options:
                    self.page_pause.clear()
                    return key
            pick = next((k for k in self.CONTINUE if k in options), None)
            if pick:
                self.say(f"→ {options[pick]}（聊天頁繼續）")
                return pick
        return self.term.choose(prompt, options)

    def __getattr__(self, name):
        return getattr(self.term, name)


class RealArm:
    """scan / pick / place / home on the follower (see agentic_sim.real_task.arm). Runs in the executor's worker
    thread; the driver is used by one routine at a time."""

    def __init__(self, args, follower, refs, hz, term):
        from auto_collect import Episodes, look  # noqa: F401  (look: D455 at park)
        from finals_reach import in_zone, safe_zone
        from real_route import check_calibration, run_dir
        from agentic_sim.real_kinematics import ArmModel, find_calibration
        from agentic_sim.real_place import Placer, beige_slots, camera_from_pose, make_corr
        from agentic_sim.real_route import Driver, Track, load_route

        self.args, self.term = args, term
        self.data, self.route = load_route(Path(args.route))
        check_calibration(self.data, refs, leader=False)
        self.park, self.channel = self.data["park"]["pose"], self.data["channel"]["command"]
        self.support = self.data["park_support"]
        self.quads = json.loads(Path(args.trays).read_text())["quads"]
        self.last_over = self.ignore_over = None      # what blocked the last look; a spot to see past (scan)
        self.cam = camera_from_pose(args.pose)
        self.model = ArmModel.from_file(find_calibration(args.follower_id), ROOT)
        self.corr = make_corr(args.corr)
        self.zone = safe_zone(self.model, self.corr, args.follower_id, args.corr, ROOT / "outputs/d455")
        self.in_zone = in_zone
        self.slot_poses = beige_slots(self.cam, self.quads)          # [(xy m, tray yaw)] P1-P4
        self.slots = [tuple(float(v) for v in p) for p, _ in self.slot_poses]
        from agentic_sim import real_plush
        self.plush_slot_pose = real_plush.slot(self.cam, self.quads)  # beige P0 (configs/real_plush.json)
        self.plush_slot = tuple(float(v) for v in self.plush_slot_pose[0])
        self.plush_policy, self.plush_grasp_z = None, None
        self.plush_method = "act" if args.plush_policy else "program"   # the executor's progress label
        self.plushes, self.last_bgr = [], None                         # last scan's plush detections and image
        self.plush_placed = False      # a plush was released at P0 this session (PARK_RELOOK: the start-pose looks miss it)
        self.plush_beige = None        # where the last park look saw the plush in the beige tray (PARK_RELOOK)
        # one D455 user at a time: 12/08 a 重新開始 during the done-state watch look opened it twice -> "Device or
        # resource busy" (errno 16); the second look now waits for the first instead of failing
        self.d455_lock = threading.Lock()
        self.release_pct = None                                        # gripper opening that lets go of the held object
        self.driver = Driver(follower, term, run_dir(Path(args.route), "task"), hz=hz, drive_leader=False)
        self.driver.gripper_speed = 150.0
        self.placer = Placer(self.driver, self.model, self.corr, speed=75.0)
        self.eps = Episodes(self.driver, self.placer, np.random.default_rng(0))
        self.misses = []        # block targets (mount x, y m) the program grasp missed this session
        self.Track = Track
        self.home_xyz = self.model.ee(self.park)
        self.pan_xy = tuple(self.model.pan_origin[:2])
        self.where = "park"
        self.driver.arm_at(self.park)

    # ---- moves ------------------------------------------------------------------------------------
    def _to_start(self):
        from agentic_sim.real_route import follow
        if self.where == "park":
            follow(self.driver, self.route, ("停放位", "起姿"))
            self.where = "start"

    def rest(self, open_gripper=True, phase=None):
        """Back to the start pose and stay there (between blocks, as auto collection does since 11/27: the D455 sees
        both trays from there, so the next look, the landing check and the next pick need no trip to park)."""
        from agentic_sim.real_grasp import lift_and_return
        from agentic_sim.real_place import OPEN_PCT
        from agentic_sim.real_route import follow
        if self.where in ("park", "start"):
            return
        if open_gripper:
            self.placer.set_grip(OPEN_PCT, "張開")
        back = lift_and_return(self.driver.target, self.channel, self.args.follower_id)
        if back is not None:
            follow(self.driver, back, ("目前位置", "起姿"))
        else:
            from agentic_sim.real_route import retimed, pose
            follow(self.driver, retimed([dict(self.driver.target),
                                         pose(self.channel) | {"gripper": self.driver.target["gripper"]}]),
                   ("目前位置", "起姿"))
        self.where = "start"

    def at_start(self) -> bool:
        return self.where == "start"

    def home(self, open_gripper=True, phase=None):
        """To park: standby (someone reaches into the trays), the end of an order, keyboard end, shutdown."""
        from agentic_sim.real_place import OPEN_PCT
        from agentic_sim.real_route import follow
        if self.where == "park":
            return
        if open_gripper:
            self.placer.set_grip(OPEN_PCT, "張開")
        self.rest(open_gripper=False)
        self.driver.target = self.driver.target | {"gripper": self.channel["gripper"]}
        follow(self.driver, self.route.reverse(), ("起姿", "停放位"))
        self.where = "park"

    def tray_shift_mm(self) -> dict:
        """The trays now against TRAYS (the corners the task places by): mm per tray (12/04: a tray moved since the
        reference puts P1-P4 / P0 on its rim); None for a tray whose rim fit lost its shape (something by the rim).
        Raises when the trays are not found (a hand, blocks on the rim)."""
        from agentic_sim.real_d455 import open_aligned
        from agentic_sim.real_locate import quad_shape_off_mm, quad_shift_mm, reference_quads
        with self.d455_lock:
            read, _, stop = open_aligned(self.args.serial)
            try:
                for _ in range(10):
                    bgr, _ = read()
            finally:
                stop()
        outer = json.loads(Path(self.args.trays).read_text()).get("method") == "outer rim"
        now = reference_quads(bgr, outer=outer)
        off = quad_shape_off_mm(self.cam, self.quads, now)
        return {t: None if off.get(t, 0) > TRAY_SHAPE_OFF_MM else d
                for t, d in quad_shift_mm(self.cam, self.quads, now).items()}

    def scan(self):
        from auto_collect import snapshot
        from agentic_sim.real_d455 import open_aligned
        # From the start pose the raised arm is in the view: left out by its segments at the reading (at park it
        # stays folded below the trays).
        arm = self.model.segments(self.driver.read()) if self.where == "start" else None
        for attempt in range(3):
            try:
                with self.d455_lock:
                    read, _, stop = open_aligned(self.args.serial)
                    try:
                        plushes, last = [], {}
                        blocks = snapshot(read, self.cam, self.quads, plushes=plushes, arm=arm, last=last) + plushes
                        bgr, depth, info = last["bgr"], last["depth"], last["info"]   # the last voted frame
                        self.plushes, self.last_bgr = plushes, bgr
                    finally:
                        stop()
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(2.0)     # another program holding it (d455 preview): busy until it lets go
        from agentic_sim.real_d455 import DEPTH_FAR_MAX, depth_far_share
        far = depth_far_share(depth, self.quads)
        if far > DEPTH_FAR_MAX:     # 12/11: a broken depth image lost the plush and blocks: nothing on it is trusted
            print(f"（D455 深度畫面壞了：托盤一帶 {far:.0%} 讀成 1 m 外。重插 D455 的 USB 線）", flush=True)
            self.last_over = None
            self.last_look = self._save_look(bgr, depth, arm, blocks, True)
            return blocks, False, (f"D455 深度畫面異常（托盤一帶 {far:.0%} 讀成 1 m 外）；重插 D455 的 USB 線，"
                                   f"恢復前手臂不夾、不算送達")
        occluded = bool(info.get("occluded"))
        self.last_over = info.get("over_where") if occluded else None
        ign = self.ignore_over
        if occluded and ign and self.last_over and math.hypot(self.last_over["xy"][0] - ign["xy"][0],
                                                              self.last_over["xy"][1] - ign["xy"][1]) < IGNORE_OVER_M:
            occluded = False        # the operator said this spot is not a hand (the executor's occluded question)
        relook = False
        if os.environ.get("PARK_RELOOK"):
            # 12/08 finals venue: from the start pose the raised arm hides the beige tray's near half in the image and
            # its unmasked part (competition arm vs model) merges with a plush lying there: every start-pose look read
            # "occluded" (the plush was asked for again and picked again). The park look, where the arm stays low,
            # sees it: remember where it lies; at the start pose an occlusion over the beige tray near it is that
            # plush. Back to park only while a placed plush has not been seen there yet.
            if self.where == "park":
                seen = [(p["x"], p["y"]) for p in plushes if p.get("tray") == "beige"]
                self.plush_beige = seen[0] if seen else None
            over = self.last_over or {}
            if occluded and self.where == "start" and over.get("tray") == "beige":
                if self.plush_beige is not None and math.hypot(over["xy"][0] - self.plush_beige[0],
                                                               over["xy"][1] - self.plush_beige[1]) < PLUSH_OVER_M:
                    occluded = False
                elif self.plush_placed:
                    relook = True
        k = float(info.get("depth_scale", 1.0))
        if abs(k - 1.0) > 0.03:   # the drift is corrected against the table; a large one is worth a look
            print(f"（D455 深度漂移 {(k - 1) * 100:+.1f}%，已依桌面校正；相機有沒有移動看 d455-restore 的標記比對）", flush=True)
        self.last_look = self._save_look(bgr, depth, arm, blocks, occluded)
        if relook:
            print("（起姿看不清米盤上的玩偶：回停放位再看一次）", flush=True)
            self.plush_placed = False       # once: the park look records where it lies (or that it is not there)
            self.home()
            return self.scan()
        return blocks, not occluded, over_reason(info) if occluded else ""

    def _save_look(self, bgr, depth, arm, blocks, occluded) -> str:
        """Every look kept, so a failed grasp can be replayed offline (the grasp-refine skill): outputs/looks/<run>/
        look-HHMMSS.png (the arm mask in red, the detections in green) and .npz (colour + aligned depth, the arm
        segments; none at park). Returns the .npz path relative to the repo, as the grasp trials log it."""
        import cv2
        from agentic_sim.real_plush import arm_mask
        out = ROOT / "outputs/looks" / Path(self.args.events).stem
        out.mkdir(parents=True, exist_ok=True)
        stem = out / f"look-{time.strftime('%H%M%S')}"
        img = bgr.copy()
        if arm:
            mask = arm_mask(depth, self.cam, arm)
            img[mask] = (0.5 * img[mask] + [0, 0, 127]).astype(np.uint8)
        for b in blocks:
            u, v = self.cam.project([[b["x"], b["y"], b.get("z_top", 0.03)]])[0].astype(int)
            cv2.circle(img, (int(u), int(v)), 6, (0, 255, 0), 2)
            cv2.putText(img, f"{b['color']} {b.get('tray', '')}", (int(u) + 8, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 255, 0), 1)
        cv2.putText(img, f"{'start-pose' if arm else 'park'} look: {len(blocks)} blocks" + ("  OCCLUDED" if occluded else ""), (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.imwrite(str(stem) + ".png", img)
        np.savez_compressed(str(stem) + ".npz", bgr=bgr, depth=depth,
                            arm=np.array([[*a, *b, r] for a, b, r in (arm or [])]).reshape(-1, 7))
        return str(Path(str(stem) + ".npz").relative_to(ROOT))

    def pick(self, block, phase=None, trial=None):
        """One grasp, logged as a trial (agentic_sim.grasp_trials; trial: extras such as the grasp-map cell)."""
        from agentic_sim import grasp_trials
        plush = block["color"] == "plush"
        if not plush:
            ok, info = self._pick_block(block, phase)
        elif self.plush_method == "act":
            ok, info = self._pick_plush_act(block, phase)
        else:
            ok, info = self._pick_plush_program(block, phase)
        info = dict(info or {})
        version = self.args.trial_label or (info.get("plan", {}).get("version") if plush else "s1") or ""
        grasp_trials.record({"object": "plush" if plush else "block", "color": block["color"],
                             "x": round(float(info.get("at", block)["x"]), 4),
                             "y": round(float(info.get("at", block)["y"]), 4),
                             "yaw_deg": round(math.degrees(float(block.get("yaw", 0.0))), 1), "success": bool(ok),
                             "reason": "" if ok else info.get("reason", "missed"),
                             "gripper_pct": info.get("gripper_pct"), "version": version,
                             "method": self.plush_method if plush else "program",
                             "source": (trial or {}).get("source", "task-server"),
                             **{k: v for k, v in (trial or {}).items() if k != "source"},
                             **{k: info[k] for k in ("plan", "outward_mm", "held_by") if k in info},
                             **({"look": self.last_look} if getattr(self, "last_look", None) else {}),
                             **({"seen": {k: info["at"][k] for k in SEEN_KEYS if k in info["at"]}}
                                if plush and isinstance(info.get("at"), dict) else {})}, self.args.trial_log)
        info.pop("at", None)
        return ok, info

    def _pick_block(self, block, phase=None):
        from agentic_sim.real_place import HELD_PCT, OPEN_PCT
        xy = (float(block["x"]), float(block["y"]))
        out = RETRY_OUT_MM * sum(math.dist(xy, m) < RETRY_NEAR_M for m in self.misses)
        phase and phase("start")
        self._to_start()
        phase and phase("grasp")
        self.release_pct = OPEN_PCT
        held, err = self.eps.grasp(block, outward_mm=out)
        self.where = "lift"
        if err or held is None or held < HELD_PCT:
            self.misses.append(xy)
            phase and phase("retreat")
            self.placer.set_grip(OPEN_PCT, "張開")
            self.rest(open_gripper=True)
            return False, {"reason": err or "missed", "gripper_pct": held, "outward_mm": out}
        self.misses = [m for m in self.misses if math.dist(xy, m) >= RETRY_NEAR_M]
        return True, {"gripper_pct": round(float(held), 1), "outward_mm": out}

    def _plush_detection(self, block, near_m=0.04):
        """The last scan's plush detection at the block (head, upright), or the block itself."""
        near = [p for p in self.plushes if math.hypot(p["x"] - block["x"], p["y"] - block["y"]) <= near_m]
        return min(near, key=lambda p: math.hypot(p["x"] - block["x"], p["y"] - block["y"])) if near else \
            {**block, "upright": True}

    def _pick_plush_program(self, block, phase=None):
        """The plush by the program grasp for its resting state (agentic_sim.real_plush.grasp_plan: sitting -> the head,
        tilted -> the tram's top end, side -> the part nearer the arm; docs/grasp-refine.md). Until p1 (12/01) a plush
        not sitting stopped for the operator to stand it up."""
        from agentic_sim.real_place import OPEN_PCT
        from agentic_sim.real_plush import grasp_plan
        det = self._plush_detection(block)
        plan = grasp_plan(det, self.pan_xy)
        info = {"plan": {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in plan.items()},
                "at": det}
        phase and phase("start")
        self._to_start()
        phase and phase("grasp")
        self.release_pct = plan["open_pct"]
        held, err = self.eps.grasp_plush(plan)
        self.where = "lift"
        self.plush_grasp_z = plan["xyz"][2]
        # The gripper reading alone (12/07): empty closes read 8.3-8.7 %, a held toy 9.8-21 % (squeezed in the tram's
        # side 10-11 %). The D455 look at the lift that used to decide 9.2-14 % called a held side grasp (10.8 %) a
        # miss: the toy hanging low under the gripper still looked like a toy on the table. Removed.
        ok = not err and held is not None and held >= plan["held_pct"]
        if not ok:
            phase and phase("retreat")
            self.placer.set_grip(OPEN_PCT, "張開")
            self.rest(open_gripper=True)
            return False, info | {"reason": err or "missed", "gripper_pct": held}
        return True, info | {"gripper_pct": round(float(held), 1)}

    def put_back(self, phase=None, stay=False):
        """Holding at the lift (a grasp-map trial): put it down where it was taken, open, home (stay: wait at the start
        pose instead, the next look taken from there)."""
        from agentic_sim.real_place import OPEN_PCT
        phase and phase("put_back")
        self.eps.put_back(self.release_pct or OPEN_PCT)
        self.where = "slot"
        (self.rest if stay else self.home)(open_gripper=True)

    def _pick_plush_act(self, block, phase=None):
        """The plush toy by its ACT policy (agentic_sim.real_policy), from the start pose to a stable lift; the
        condition and the marker are made as the converter made them for its demonstrations."""
        from agentic_sim.real_dataset import condition
        from agentic_sim.real_hardware import load_profile, open_camera
        from agentic_sim.real_place import OPEN_PCT
        from agentic_sim.real_policy import PLUSH_OPEN_PCT, ActPolicy, LatestFrames, run
        from contextlib import ExitStack
        if not self.args.plush_policy:
            return False, {"reason": "no plush ACT checkpoint (--plush-policy)"}
        if self.plush_policy is None:
            phase and phase("load")
            self.plush_policy = ActPolicy(self.args.plush_policy)
        x, y, yaw = float(block["x"]), float(block["y"]), float(block.get("yaw", 0.0)) % math.pi
        target = {"x_mm": x * 1000, "y_mm": y * 1000, "yaw_deg": math.degrees(yaw), "yaw_fold": 2}
        u, v = self.cam.project([[x, y, float(block.get("z_top", 0.1))]])[0]
        phase and phase("start")
        self._to_start()
        phase and phase("grasp")
        with ExitStack() as stack:
            readers = {name: stack.enter_context(open_camera(spec))[0]
                       for name, spec in load_profile(self.args.config)["cameras"].items()}
            cams = LatestFrames(readers)
            stack.callback(cams.close)
            out = run(self.driver, self.plush_policy, cams.frames,
                      condition=condition({"target": {"d455": target}}, "target"), marks={"target": [u, v]},
                      ee_z=lambda q: float(self.ee_of(q)[2]), phase=phase, open_pct=PLUSH_OPEN_PCT)
        self.where = "lift"
        self.plush_grasp_z = out["grasp_z"]
        if not (out["ok"] and out["held"]):
            phase and phase("retreat")
            self.placer.set_grip(OPEN_PCT, "張開")
            self.rest(open_gripper=True)
            return False, {"reason": "missed" if out["ok"] else f"policy {out['why']}", "policy": out}
        return True, {"gripper_pct": out["gripper_pct"], "policy": out}

    def ee_of(self, q):
        p = self.model.ee(q)
        return p - self.corr(p)

    def place(self, xy, phase=None):
        from agentic_sim.real_place import CLOSED_PCT, OPEN_PCT, hold_while
        if math.hypot(xy[0] - self.plush_slot[0], xy[1] - self.plush_slot[1]) < 0.01:
            return self._place_plush(phase)
        k = int(np.argmin([math.hypot(xy[0] - s[0], xy[1] - s[1]) for s in self.slots]))
        slot_xy, yaw = self.slot_poses[k]
        phase and phase("transport")
        current = dict(self.driver.target)
        plan = hold_while(self.driver, lambda: self.placer.plan_place(slot_xy, yaw, yaw, CLOSED_PCT, current))
        if isinstance(plan, str):
            self.term.choose(f"放置 P{k + 1} 沒有執行（{plan}）。扶住夾爪裡的方塊後按 o 張爪，方塊拿走", {"o": "張爪"})
            self.placer.set_grip(OPEN_PCT, "張開")
            self.home(open_gripper=True)
            return f"P{k + 1}: {plan}（方塊已由人取下）"
        self.placer.execute_place(plan, f"米盤 P{k + 1}")
        self.where = "slot"
        phase and phase("home")
        self.rest(open_gripper=True)
        return None

    def _place_plush(self, phase=None):
        """Holding the plush: carried with its bottom over the rims, released at P0 from the height it was taken."""
        from agentic_sim.real_place import OPEN_PCT, hold_while
        from agentic_sim.real_plush import place_heights
        slot_xy, yaw = self.plush_slot_pose
        phase and phase("transport")
        current = dict(self.driver.target)
        heights = place_heights(max(self.plush_grasp_z or 0.05, 0.0))
        plan = hold_while(self.driver, lambda: self.placer.plan_place(slot_xy, yaw, yaw, current["gripper"], current,
                                                                       **heights))
        if isinstance(plan, str):
            self.term.choose(f"放置 P0 沒有執行（{plan}）。扶住玩偶後按 o 張爪，玩偶拿走", {"o": "張爪"})
            self.placer.set_grip(OPEN_PCT, "張開")
            self.home(open_gripper=True)
            return f"P0: {plan}（玩偶已由人取下）"
        self.placer.execute_place(plan, "米盤 P0")
        self.where = "slot"
        phase and phase("home")
        self.rest(open_gripper=True)
        return None

    # ---- state ----------------------------------------------------------------------------------------
    # ---- keyboard operation from the chat page (agentic_sim.real_task.jog) -------------------------------
    def jog_begin(self):
        """Park -> start pose, then one smooth move onto the keyboard's own IK pose at the same point (the taught start
        pose differs by ~11 deg in the elbow: the first held tick would jump)."""
        self._to_start()
        ee = self.ee()
        yaw = self.model.radial(ee[:2])
        p, err = self._jog_pose(ee, yaw)
        if p is not None:
            self.placer.move([p], ("起姿", "鍵盤起點"))
            self.where = "jog"
        return ee, yaw, self.gripper_open()

    # tilt cap by height: near the table nearly vertical, high up nothing is under the jaws (the start pose needs 38°)
    JOG_TILT = ((0.05, 15.0), (0.10, 30.0), (9.9, 45.0))
    JOG_MAX_JOINT_DEG = 3.0     # per streamed tick (90 deg/s at 30 Hz; 80 mm/s needs <= 1.7): more = an IK flip

    def _jog_pose(self, xyz, yaw):
        """IK for the keyboard: the yaw as given (no square-block wrap, so the wrist turns smoothly), the tilt capped
        by height, the low fingertip (tilted) kept above the table. (pose, None) or (None, why)."""
        import math
        from agentic_sim.real_task.jog import Z_MIN_M
        xyz = np.asarray(xyz, float)
        cap = next(t for z, t in self.JOG_TILT if xyz[2] < z)
        reading, info = self.model.solve_yaw(xyz + self.corr(xyz), yaw, self.driver.target, cap)
        if reading is None:
            return None, (f"這個位置手臂到不了（這個高度夾爪最多傾斜 {cap:.0f}°），停住。" +
                          ("先移到手臂前方再往下。" if xyz[2] < 0.10 else ""))
        tilt = float(info.get("tilt_deg", 0.0))
        if xyz[2] < Z_MIN_M + 0.030 * math.sin(math.radians(tilt)):
            return None, f"夾爪傾斜 {tilt:.0f}°，再低指尖會碰到桌面，停住。"
        return reading | {"gripper": float(self.driver.target["gripper"])}, None

    def jog_move(self, xyz, yaw):
        """One keyboard step (tapped key): a smooth move to the next target; None = moved."""
        p, err = self._jog_pose(xyz, yaw)
        if err:
            return err
        self.placer.move([p], ("目前位置", "鍵盤微調"))
        self.where = "jog"
        return None

    def jog_stream(self, xyz, yaw):
        """One tick of a held key: the next target straight to the servos (the teleop path), checked first."""
        from agentic_sim.real_route import BODY, Paused
        d = self.driver
        if d.stop_requested():
            d.hold("operator stop")
            raise Paused("操作者暫停")
        p, err = self._jog_pose(xyz, yaw)
        if err:
            return err
        jump = max(abs(p[j] - d.target[j]) for j in BODY)
        if jump > self.JOG_MAX_JOINT_DEG:
            return f"這一步關節要轉 {jump:.1f}°（上限 {self.JOG_MAX_JOINT_DEG:.0f}°／格），停住；換個方向試試。"
        d.send(p)
        self.where = "jog"
        return None

    def jog_grip(self, open_):
        from agentic_sim.real_place import CLOSED_PCT, OPEN_PCT
        return self.placer.set_grip(OPEN_PCT if open_ else CLOSED_PCT, "張開" if open_ else "閉合")

    def jog_end(self):
        self.home(open_gripper=True)

    def at_park(self) -> bool:
        return self.where == "park"

    def ee(self):
        p = self.model.ee(self.driver.target)
        return p - self.corr(p)

    def gripper_open(self) -> bool:
        return float(self.driver.target.get("gripper", 0.0)) >= 25.0

    def layout(self) -> dict:
        """Trays (corners on the rim plane, mount m), beige slots P1-P4 and the plush slot P0, the safe grasp zone:
        the chat page draws the table to scale from these (12/02)."""
        trays = {t: np.round(self.cam.on_plane(np.asarray(q, float), 0.023)[:, :2], 4).tolist()
                 for t, q in self.quads.items()}
        slots = [{"name": f"P{i + 1}", "xy": [round(x, 4), round(y, 4)]} for i, (x, y) in enumerate(self.slots)]
        slots.append({"name": "P0", "xy": [round(v, 4) for v in self.plush_slot]})
        z = self.zone or {}
        zone = {"phi_deg": np.asarray(z.get("phi_deg", []), float).round(2).tolist(),
                "r_safe_m": np.asarray(z.get("r_safe_m", []), float).round(4).tolist(),
                "r_min_m": float(z.get("r_min_m", 0.0))} if z else None
        return {"trays": trays, "slots": slots, "zone": zone, "pan": [float(v) for v in self.pan_xy]}

    def reachable(self, xy) -> bool:
        from agentic_sim.real_place import GRASP_M, HOVER_M, OPEN_PCT
        if not self.in_zone(self.zone, xy[0], xy[1]):
            return False
        c = np.array([xy[0], xy[1], 0.0295 / 2])
        return all(self.placer.pose_for(c + [0, 0, h], 0.0, self.channel, ph, OPEN_PCT) is not None
                   for h, ph in ((HOVER_M, "hover"), (GRASP_M, "grasp")))

    def pause(self):
        self.term.pause()

    def resume(self):
        self.term.resume()

    def close(self):
        from agentic_sim.real_route import park_and_release
        if self.where != "park":
            self.home(open_gripper=False)
        park_and_release(self.driver, self.Track([dict(self.driver.target), self.park], [0.0]), self.park,
                         self.support)


def moving(session) -> bool:
    """A skill's arm routine (or a keyboard step) is running in its worker thread (keys belong to it: Esc pauses it)."""
    if session.jog.busy:
        return True
    sk = session.task.ex.skill if session.task is not None else None
    t = getattr(sk, "_thread", None)
    return t is not None and t.is_alive()


def serve(session, handler, port, log=print, term=None):
    server = SimServer(handler, port=port, backend="real", log=log)
    log(f"real task server on 127.0.0.1:{server.address[1]}  (chat: --backend real)。手臂沒在動時連按兩次 q 結束。")
    period = 1.0 / HZ
    told = stopping = False
    quit_until = 0.0              # q, then q again before this time: end (the loop never blocks on a prompt)
    try:
        while True:
            began = time.monotonic()
            server.poll(0.0)
            if server.stop_requested:       # q / the chat's /park / shutdown: no new motion, the current one ends
                if not moving(session):
                    break
                if not stopping:
                    log("收到結束：等目前的動作做完再停放（聊天頁暫停中的話先按繼續）。")
                    stopping = True
                time.sleep(period)
                continue
            session.step()
            ex = session.task.ex if session.task is not None else None
            waiting = ex is not None and ex.waiting_operator and ex.skill is None
            if waiting and not told:
                log("待命：手臂在停放位。操作者處理完（例如取走缺料的方塊）後，在這裡按 c，或在聊天說「好了，繼續」。")
                told = True
            told = told and waiting
            key = term.key(0.0) if term is not None and not moving(session) and not term.page_pause.is_set() else None
            if key == "c" and waiting:
                ex.operator_continue()
                log("繼續：重新觀測粉盤。")
            elif key == "q":
                if time.monotonic() < quit_until:
                    log("結束伺服器：手臂回停放位，確認支撐後關扭力。")
                    server.stop_requested = True
                else:
                    log("要結束伺服器（手臂回停放位、確認支撐後關扭力），5 秒內再按一次 q。")
                    quit_until = time.monotonic() + 5.0
            elif key == "esc":
                log("手臂沒有在動，Esc／Ctrl-C 只在動作中暫停。要結束伺服器按 q。")
            time.sleep(max(0.0, period - (time.monotonic() - began)))
    finally:
        server.close()


def parser(description=__doc__) -> argparse.ArgumentParser:
    """The rig options (also tools/grasp_map.py)."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", default=None, help="simulated table: colours in the pink tray, e.g. blue,blue,red,yellow")
    ap.add_argument("--config", default=str(ROOT / "outputs/single.local.yaml"))
    ap.add_argument("--route", default=str(ROOT / "outputs/routes/right-park-channel-261125.json"))
    ap.add_argument("--trays", default=str(ROOT / "outputs/261125-trays/trays.json"))
    ap.add_argument("--pose", default=str(ROOT / "outputs/d455/pose_261125.json"))
    ap.add_argument("--corr", default="21,-1.3,20")
    ap.add_argument("--serial", default="038122250316")
    ap.add_argument("--follower-id", default="my_awesome_follower_arm")
    ap.add_argument("--standby-after", type=int, default=None,
                    help="finals: after this many deliveries wait at park until the operator presses c (e.g. 2)")
    ap.add_argument("--plush-policy", default=None,
                    help="ACT checkpoint (…/pretrained_model) for the plush toy; without it the program grasp")
    ap.add_argument("--trial-label", default=None,
                    help="version label of the grasp trials (default: s1 for blocks, the plush grasp version)")
    ap.add_argument("--trial-log", default=str(ROOT / "outputs/grasp_trials.jsonl"))
    ap.add_argument("--events", default=str(ROOT / f"outputs/task/real-{time.strftime('%y%m%d-%H%M%S')}.jsonl"))
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    port = int(load(ROOT / "configs/sim_server.yaml")["servers"]["real"]["port"])

    if args.fake:
        from agentic_sim.real_task.arm import FakeArm
        rng = np.random.default_rng(0)
        from agentic_sim.real_task.arm import FAKE_PLUSH_AT
        colors = [c for c in args.fake.split(",") if c != "plush"]
        # with the plush the blocks leave it the near-right pink corner
        x0, y0, step = (0.165, 0.205, 0.04) if "plush" in args.fake.split(",") else (0.20, 0.10, 0.05)
        xs = [(x0 + step * (i % 3), y0 + step * (i // 3)) for i in range(len(colors))]
        items = [{"color": c, "x": x, "y": y, "yaw": float(rng.uniform(0, 1.5))} for c, (x, y) in zip(colors, xs)]
        if "plush" in args.fake.split(","):          # FAKE_TABLE=red,red,blue,yellow,plush: the toy in the pink corner
            items.append({"color": "plush", "x": FAKE_PLUSH_AT[0], "y": FAKE_PLUSH_AT[1], "yaw": 0.4})
        arm = FakeArm(items, seconds=1.0)
        session = RealSession(arm, event_log=args.events, standby_after=args.standby_after)
        serve(session, RealHandler(session, fake=True), port)
        return 0

    from real_route import Terminal, real_devices
    with Terminal() as raw:
        term = ServerTerminal(raw)
        term.say("實機任務伺服器：聊天下單 → 執行器 → 手臂。開扭力前確認：follower 在停放位、扭力關；"
                 "粉盤方塊在橘色弧線內；米盤 P1-P4 清空；工作區淨空。Esc 原地暫停。")
        if term.choose("y 開始（開扭力）／n 離開", {"y": "開始", "n": "離開"}) != "y":
            return 0
        with real_devices(args.config, "right", leader=False) as (_, follower, refs, hz):
            arm = RealArm(args, follower, refs, hz, term)
            try:
                try:
                    shift = arm.tray_shift_mm()
                    moved = {t: d for t, d in shift.items() if d is not None and d > TRAY_MOVED_MM}
                    unsure = [t for t, d in shift.items() if d is None]
                    if unsure:
                        term.say("托盤位置檢查：" + "、".join({'pink': '粉盤', 'beige': '米盤'}.get(t, t) for t in unsure)
                                 + "盤緣附近有東西（玩偶或積木）擋住，邊緣抓不準，這個盤略過")
                    if moved:
                        names = "、".join(f"{ {'pink': '粉盤', 'beige': '米盤'}.get(t, t)} {d} mm" for t, d in moved.items())
                        term.say(f"⚠ 托盤跟 TRAYS 記錄的位置不一樣：{names}。放置點會放歪。"
                                 f"推回原位（tools/lab_day.sh overlay），或重拍 reference + trays 後 rig-save。")
                        if term.choose("c 照樣開始／n 離開", {"c": "照樣開始", "n": "離開"}) != "c":
                            return 0
                    else:
                        term.say(f"托盤位置檢查：{shift} mm，跟 TRAYS 一致")
                except Exception as error:  # noqa: BLE001 - a check only: the task can still start
                    term.say(f"托盤位置檢查略過（{error}）")
                session = RealSession(arm, log=term.say, event_log=args.events, standby_after=args.standby_after)
                serve(session, RealHandler(session), port, log=term.say, term=term)
            finally:
                arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
