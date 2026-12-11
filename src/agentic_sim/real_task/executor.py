"""TaskExecutor on the real arm: the decisions (ledger, orders, questions, shortage, no_return) are the executor's own;
only what touches the world is replaced:

  skills       Pick / Place / Home / Hold / Observe -> agentic_sim.real_task.skills (hardware routines in a thread)
  _in()        tray membership from the last D455 scan (Tracker), not from simulator positions
  associate()  D455 items already carry their tracker ID
  reachable()  the arm's safe grasp zone + IK (RealArm) instead of the simulator's EE controller
  slots        the beige slots P1-P4 of the rig (configs/real_slots.json via the D455 pose); the plush toy has its
               own slot P0 (configs/real_plush.json) and is picked by the arm's plush_method: the program grasp across
               the head ("program", default) or its ACT policy ("act", with a checkpoint)

Always: snapshot observations (choices only from the last look, taken at park), shortage options substitute / wait.
Extra deliveries are taken back to the pink tray; REAL_NO_RETURN=1 is the finals rule (nothing is taken back; a held
block the order no longer needs is delivered or held until removed on site).
"""

from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace

import numpy as np

from agentic_sim.config import load
from agentic_sim.task.executor import TaskExecutor
from agentic_sim.task.skills import Obs, World
from agentic_sim.real_task.skills import SKILLS
from agentic_sim.real_task.tracker import EDGE_M, PLUSH

AWAY = np.array([9.0, 9.0, 0.0])   # obs position of a block that is in no tray (taken away / not seen)
BACK_M = 0.025      # an unverified place's block seen this close to where it was taken: it never left (slipped back)
LATE_M = 0.035      # ... seen this close to its slot in the beige tray by a later look: it did land
WATCH_S = 3.0       # order done, arm at park: a quiet look this often, so blocks taken from the trays show in the order
GONE_LOOKS = 3      # fewer of a delivered colour in the beige tray in this many clear park looks in a row: taken away
                    # (12/04 evening, 2: a yellow against the rim and the plush, both still there, were sent again)
PLUSH_HIDES_M = 0.08    # a delivered block this close to the plush in the beige tray may be hidden by it (not "gone")
OCCLUDED_LOOKS = 4      # this many unclear looks in a row with the same thing over the trays: ask the operator
OCCLUDED_SAME_M = 0.03  # ... "the same": its place this close (a hand moves; a fallen plush does not)
OCCLUDED_RELOOK_S = 3.0  # with that question open, look again this often: moved away, the question goes by itself


class CtrlStub:
    """The few controller fields the executor reads outside its skills."""

    def __init__(self, arm):
        self.arm = arm
        self.pan = np.array([*arm.pan_xy, 0.0], float)
        self.p = SimpleNamespace(gripper_open=1.0, gripper_closed=0.0, home_ee=arm.home_xyz)

    @property
    def state(self):
        at_park = self.arm.at_park()
        return SimpleNamespace(pos=np.asarray(self.arm.home_xyz if at_park else self.arm.ee(), float),
                               gripper=1.0 if self.arm.gripper_open() else 0.0)


def real_task_config(arm, path: str = "configs/task.yaml", standby_after: int | None = None) -> dict:
    cfg = load(path)
    cfg["standby_after"] = standby_after
    # Extra deliveries go back to the pink tray (return_xy; 12/08 finals venue, Thor patch; the default since 12/11).
    # REAL_NO_RETURN=1: the finals rule instead, nothing is taken back and extras are left for the operator
    cfg["no_return"] = os.environ.get("REAL_NO_RETURN", "0") == "1"
    cfg["observation"] = {**(cfg.get("observation") or {}), "snapshot": True}
    cfg["shortage"] = {**cfg["shortage"], "options": ["substitute", "wait"]}
    cfg["standby"] = {**(cfg.get("standby") or {}), "observe_after_s": 0.2}
    cfg["placement_slots"] = [list(map(float, s)) for s in arm.slots]
    return cfg


class RealTaskExecutor(TaskExecutor):
    def __init__(self, arm, tracker, cfg: dict, dt: float = 1 / 30, log=print, event_log: str | None = None):
        # skip_unreachable (set below): 12/02 a dark green 42 cm out was tried twice (IK 無解), then the question said
        # the tray had none left
        world = World(trays={"storage": {}, "placement": {}}, edge=EDGE_M, colors=tracker.colors, init_pos=[],
                      home=np.asarray(arm.home_xyz, float), slots=[list(s) for s in cfg["placement_slots"]])
        super().__init__(CtrlStub(arm), world, cfg, dt, log=log, event_log=event_log)
        self.arm, self.tracker = arm, tracker
        self.skip_unreachable = True
        self.camera = "d455"        # observations come from Observe skills (the D455 at park)
        self.t_origin = time.monotonic()
        # Finals: after this many verified deliveries the arm goes to standby (park) and takes no new look until
        # the operator is done (operator_continue): there someone takes the shortage colour away (11/22 rules).
        self.standby_after = self.standby_cfg = cfg.get("standby_after")
        self.round_base, self.round_done = 0, True     # deliveries before this round; the last round finished
        self.retryable: set = set()     # blocks skipped after missed grasps: they still lie in the tray
        self.park_pending = False       # a shortage question is open and the empty arm is not at park
        self.placed: list = []          # slot targets this task has placed into (occupied for the whole task)
        # places that ended not verified, settled by the next clear look (_settle_unverified): 12/04 a yellow slipped
        # back to where it was taken, its slot stayed taken, and with P1-P4 full the arm held the next yellow until
        # someone took it off; the plush went over the rim / landed off P0 and was ordered again
        self.unverified: list = []
        self.pick_xy: dict = {}         # block -> where its last pick aimed
        # 12/04: blocks taken from the trays on the sly must show in the order: a delivered block missing from the
        # beige tray in GONE_LOOKS clear looks from park is taken off the delivered count (and delivered again);
        # with the order done the arm keeps looking every WATCH_S from park (quiet: no progress line, no task_done)
        self.slot_of: dict = {}         # delivered block -> the slot it was placed into
        self.missing_looks: dict = {}   # colour -> clear park looks in a row with fewer of it in the beige tray
        self.next_watch = None
        # 12/04 evening: the plush stood at the beige tray's edge, cut by the image, not recognised; read as a hand
        # over the tray, the arm looked again every second for good. Now the same spot unclear OCCLUDED_LOOKS times
        # asks the operator (move it, or "not a hand": the arm then ignores that spot)
        self.unclear_run: list = []
        self.next_occluded_look = None
        self.waiting_operator = False
        self.hooks.append(self._standby_hook)

    def seed_placement(self):
        """Before the first order: what the last look saw in the beige tray counts as wanted and delivered (12/11 lab:
        after 重新開始 with a blue and a red still in the beige tray, 「one blue one red one dog」 sent another blue
        and asked for a red). Taken away later, the park looks take it off again (delivered_removed)."""
        tr, counts = self.tracker, {}
        for b, c in enumerate(tr.colors):
            if tr.tray[b] == "placement" and b not in self.delivered_blocks:
                self.delivered_blocks[b] = c
                counts[c] = counts.get(c, 0) + 1
        if counts:
            self._write(self.ledger.baseline(counts, self.t))

    def step(self, obs):
        q = self.question
        if q is not None and q["kind"] == "occluded" and self.skill is None:
            from agentic_sim.task.camera import Observe
            if self.next_occluded_look is None or self.t >= self.next_occluded_look:
                self.next_occluded_look = self.t + OCCLUDED_RELOOK_S
                state = self.state
                self._start(Observe, purpose="standby", needed=list(self.ledger.needed()))
                self.state = state
        if self.park_pending and self.skill is None and self.question is not None:
            from agentic_sim.task.skills import Home
            self.park_pending = False             # the planner waits on the open question: park it from here
            state = self.state
            self._start(Home, purpose="park")
            self.state = state
        return super().step(obs)

    def retry_skipped(self):
        """The operator continued, asked for a look or ordered again: try the blocks skipped after misses once more
        (they were left in the tray; maybe straightened). A dropped block (uncertain) stays out."""
        for b in self.retryable:
            self.skipped.discard(b)
            self.attempts[b] = 0
        self.retryable.clear()

    def _standby_hook(self, e: dict):
        if e["kind"] == "question" and e.get("qkind") == "shortage" and self.holding is None and not self.arm.at_park():
            self.park_pending = True   # the arm rests at the start pose between blocks: park before anyone restocks
        if e["kind"] == "block_skipped" and e.get("reason") != "dropped":
            self.retryable.add(e["block"])
        elif e["kind"] == "order" or (e["kind"] == "answer" and e.get("choice") == "wait"):
            self.retry_skipped()       # 等補料 after misses: the operator may have straightened the block
        if e["kind"] == "task_done":
            self.round_done = True
        elif e["kind"] == "order" and self.round_done:      # a new round: count its deliveries, standby once again
            self.round_done, self.round_base, self.standby_after = False, len(self.delivery_seq), self.standby_cfg
            self.round_t0, self.round_waited, self.wait_t0 = e["t"], 0.0, None
        if e["kind"] == "waiting_operator":
            self.wait_t0 = e["t"]
        elif e["kind"] == "operator_continue" and getattr(self, "wait_t0", None) is not None:
            self.round_waited += e["t"] - self.wait_t0
            self.wait_t0 = None
        if e["kind"] == "task_done" and getattr(self, "round_t0", None) is not None:
            n = len(self.delivery_seq) - self.round_base
            total = e["t"] - self.round_t0
            self.round_t0 = None
            self.emit("round_time", delivered=n, seconds=round(total, 1), waited=round(self.round_waited, 1))
        if e["kind"] == "verified" and self.standby_after \
                and len(self.delivery_seq) - self.round_base == int(self.standby_after) \
                and not self.waiting_operator and self.ledger.needed():     # done already: no standby
            self.waiting_operator = True
            self.standby()
            self.emit("waiting_operator", delivered=len(self.delivery_seq))

    def view(self) -> dict:
        return {**super().view(), "waiting_operator": self.waiting_operator,   # the chat's 「好了，繼續」
                "slots": self.slot_view(), "placement_blocks": self.placement_blocks()}

    def pick_view(self) -> dict:
        # the beige tray holds P1-P4 (the plush has P0): the chat caps 「全部夾完」 and refuses an order needing more
        return {**super().pick_view(), "capacity": len(self.cfg["placement_slots"])}

    def placement_blocks(self) -> list:
        """Blocks the last look saw in the beige tray, where they are (the chat page's map)."""
        tr = self.tracker
        return [{"color": c, "xy": [round(float(tr.pos[b][0]), 4), round(float(tr.pos[b][1]), 4)]}
                for b, c in enumerate(tr.colors) if tr.tray[b] == "placement"]

    def slot_view(self) -> list:
        """The beige slots for the chat page's map (12/02): what the last look saw in each (within 4 cm), or "placed"
        when this task placed there and the look did not see it."""
        tr, out = self.tracker, []
        named = [(f"P{i + 1}", xy) for i, xy in enumerate(self.cfg["placement_slots"])]
        if getattr(self.arm, "plush_slot", None) is not None:
            named.append(("P0", self.arm.plush_slot))
        for name, xy in named:
            seen = next((c for b, c in enumerate(tr.colors) if tr.tray[b] == "placement"
                         and np.hypot(tr.pos[b][0] - xy[0], tr.pos[b][1] - xy[1]) < 0.04), None)
            used = any(np.hypot(xy[0] - p[0], xy[1] - p[1]) < 0.02 for p in self.placed)
            out.append({"name": name, "color": seen or ("placed" if used else None)})
        return out

    def look_now(self):
        """The chat's 看桌面 while a task is open and the arm idle at park: one D455 look (the Observe skill), so the
        ledger's view of both trays and the chat's map follow what the operator moved."""
        if self.skill is not None:
            if self.skill.name == "observe":       # a look is on (the idle watch every WATCH_S): that one counts
                return
            raise RuntimeError("手臂正在動作，等它做完再看")
        if self.waiting_operator:
            raise RuntimeError("手臂待命中：處理完說「好了，繼續」，手臂就會重看")
        self.retry_skipped()
        self.observe_at = self.t

    def operator_continue(self):
        if self.waiting_operator:
            self.retry_skipped()
            self.waiting_operator = False
            self.standby_after = None           # once per task
            if self.inventory is not None:
                self.inventory["stale"] = True
            self.emit("operator_continue")

    def _look(self, reason: str):
        if self.waiting_operator:
            self.state = "waiting"
            return None
        return super()._look(reason)

    def _start(self, cls, **params):
        if cls.name == "place" and params.get("tray") == "placement" and params.get("xy") is not None:
            self.placed.append([float(v) for v in params["xy"]])
            self.slot_of[params["block"]] = [float(v) for v in params["xy"]]
        if cls.name == "pick" and "block" in params:     # shown in the chat's progress line
            b = params["block"]
            plush = self.tracker.colors[b] == PLUSH
            params["method"] = getattr(self.arm, "plush_method", "program") if plush else "program"
            xy = (params.get("target") or {}).get("xy")
            self.pick_xy[b] = [float(v) for v in (xy if xy is not None else self.tracker.pos[b][:2])]
        return super()._start(SKILLS.get(cls.name, cls), **params)

    def _skill_done(self, sk):
        super()._skill_done(sk)
        r = sk.result
        if sk.name == "pick" and sk.params.get("purpose") == "retrieve" and self.holding is not None:
            slot = self.slot_of.pop(sk.params["block"], None)     # out of the beige tray: its slot is free again
            if slot is not None:
                self.placed = [p for p in self.placed if np.hypot(p[0] - slot[0], p[1] - slot[1]) >= 0.02]
        if sk.name == "place" and sk.params.get("tray") == "placement" and r.status == "uncertain":
            b = sk.params["block"]
            self.unverified.append({"block": b, "color": self.color(b), "slot": [float(v) for v in sk.params["xy"]],
                                    "pick_xy": self.pick_xy.get(b)})

    def _track_unclear(self, clear: bool):
        q = self.question
        if clear:
            self.unclear_run = []
            if q is not None and q["kind"] == "occluded":     # moved away: the question goes by itself
                self.emit("question_dropped", id=q["id"], reason="view_clear")
                self.question = None
                if self.state == "waiting":
                    self.state = "running"
            return
        where = getattr(self.arm, "last_over", None)
        if not where:
            self.unclear_run = []
            return
        if self.unclear_run and np.hypot(where["xy"][0] - self.unclear_run[-1]["xy"][0],
                                         where["xy"][1] - self.unclear_run[-1]["xy"][1]) > OCCLUDED_SAME_M:
            self.unclear_run = []
        self.unclear_run.append(where)
        if len(self.unclear_run) >= OCCLUDED_LOOKS and q is None and self.holding is None:
            x, y = (round(v * 1000) for v in where["xy"])
            self.next_occluded_look = None
            self._ask("occluded", f"Something has stayed over the {where.get('tray') or 'tray'} at ({x}, {y}) mm, "
                      f"{where.get('height_mm')} mm high, for {len(self.unclear_run)} looks. Move it (the arm goes on "
                      f"by itself), or say it is not a hand (cleared).", ("cleared",), where=where)

    def _apply_answer(self, qid, choice, kw):
        q = self.question
        if q is not None and q["id"] == qid and q["kind"] == "occluded" and choice in q["options"]:
            self.emit("answer", id=qid, choice=choice)
            self.arm.ignore_over = q.get("where")     # that spot is not a hand: the next looks see past it
            self.question, self.unclear_run = None, []
            if self.state == "waiting":
                self.state = "running"
            self.observe_at = self.t
            return
        return super()._apply_answer(qid, choice, kw)

    def observe(self, reason: str, camera: dict | None = None) -> dict:
        clear = camera is not None and bool(camera.get("clear"))
        if camera is not None:
            self._track_unclear(clear)
        if clear and self.unverified:
            self._settle_unverified()
        if reason == "watch" and not clear:
            self._last_clear = False        # an idle look with a hand in the trays: no "看不清" line in the chat
        o = super().observe(reason, camera)
        if clear and self.arm.at_park():    # from the start pose the raised arm can hide the near slots
            self._check_delivered_present()
        return o

    def _check_delivered_present(self):
        """Per colour, not per tracker ID (12/04 evening: a look that missed the plush made its ID unseen, and a
        detection matched to another ID would do the same): the delivered blocks of a colour minus those of that
        colour seen in the beige tray (or hidden by the plush there) are missing; missing in GONE_LOOKS park looks in a
        row, they are taken off the delivered count, those IDs first that the look did not see."""
        tr, led = self.tracker, self.ledger
        plush_xy = [tr.pos[b] for b in range(len(tr)) if tr.colors[b] == PLUSH and tr.tray[b] == "placement"]
        for c in {col for col in self.delivered_blocks.values()}:
            ours = [b for b, col in self.delivered_blocks.items() if col == c]
            seen = sum(1 for b in range(len(tr)) if tr.colors[b] == c and tr.tray[b] == "placement")
            hidden = 0 if c == PLUSH else sum(
                1 for b in ours if tr.tray[b] != "placement" and any(
                    np.hypot(tr.pos[b][0] - p[0], tr.pos[b][1] - p[1]) < PLUSH_HIDES_M for p in plush_xy))
            missing = len(ours) - seen - hidden
            if missing <= 0:
                self.missing_looks.pop(c, None)
                continue
            self.missing_looks[c] = self.missing_looks.get(c, 0) + 1
            if self.missing_looks[c] < GONE_LOOKS:
                continue
            self.missing_looks.pop(c, None)
            for b in sorted(ours, key=lambda b: tr.tray[b] == "placement")[:missing]:
                del self.delivered_blocks[b]
                slot = self.slot_of.pop(b, None)
                if slot is not None:
                    self.placed = [p for p in self.placed if np.hypot(p[0] - slot[0], p[1] - slot[1]) >= 0.02]
                self._write(led.verified(c, -1, self.t, b))
                self._asked_shortage = None     # none left to send again: the shortage question may come again
                self.emit("delivered_removed", block=b, color=c, need=led.need(c))

    def _plan(self):
        if (self.state == "done" and self.holding is None and not self.waiting_operator and self.arm.at_park()
                and self.ledger.revision > 0 and not self.ledger.needed()):
            if self.next_watch is None:
                self.next_watch = self.t + WATCH_S
            if self.t + 1e-9 >= self.next_watch:
                from agentic_sim.task.camera import Observe
                self.next_watch = None
                self._start(Observe, purpose="watch", needed=[])
                self.state = "done"         # a quiet look: the order stays done unless the look changes it
                return
        else:
            self.next_watch = None
        return super()._plan()

    def _settle_unverified(self):
        """Each place that ended not verified, by this (clear) look: the block in the beige tray at its slot (the plush:
        anywhere in the beige tray) -> delivered after all; the block back in the storage tray where it was taken (the
        plush: anywhere in storage) -> it never arrived, its slot is free again. Otherwise it stays open."""
        tr, keep = self.tracker, []
        dist = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))      # noqa: E731
        for u in self.unverified:
            c, slot, plush = u["color"], u["slot"], u["color"] == PLUSH
            ours = [b for b in range(len(tr)) if tr.colors[b] == c and b not in self.delivered_blocks
                    and b != self.holding]
            landed = [b for b in ours if tr.tray[b] == "placement" and (plush or dist(tr.pos[b], slot) < LATE_M)]
            if landed:
                b = landed[0]
                self.delivered_blocks[b] = c
                self.delivery_seq.append(c)
                self._write(self.ledger.clear_uncertain(c, self.t, b, "seen_in_placement"))
                self._write(self.ledger.verified(c, +1, self.t, b))
                self.emit("late_verified", block=b, color=c, xy=[round(float(v), 4) for v in tr.pos[b][:2]])
                self._report_over()
                continue
            back = [b for b in ours if tr.tray[b] == "storage"
                    and (plush or (u["pick_xy"] is not None and dist(tr.pos[b], u["pick_xy"]) < BACK_M))]
            if back:
                self.placed = [p for p in self.placed if dist(p, slot) >= 0.02]
                self._write(self.ledger.clear_uncertain(c, self.t, u["block"], "seen_back_in_storage"))
                self.emit("not_delivered", block=u["block"], color=c, seen=back[0],
                          xy=[round(float(v), 4) for v in tr.pos[back[0]][:2]])
                continue
            keep.append(u)
        self.unverified = keep

    def _slot_busy(self, b: int) -> bool:
        # 12/07: blocks left on the plush spot (P0): the arm picked the plush, then held it and asked for removal
        return self.tracker.colors[b] == PLUSH and getattr(self.arm, "plush_slot", None) is not None \
            and self.free_slot(b) is None

    RETURN_MIN_R = 0.25     # 12/08: first tries nearer the base missed half the time on the competition arm

    def return_xy(self, b: int):
        """Where a block taken back (an extra delivery, a held block the order no longer needs) goes: a free spot in
        the pink tray inside the safe grasp zone and at least RETURN_MIN_R from the base, the one farthest from the
        other blocks. The simulator's executor puts it back at its start position; the real arm has none (12/08)."""
        arm = getattr(self.arm, "cam", None) and self.arm
        if not arm or "pink" not in (getattr(arm, "quads", None) or {}):
            return None
        q = np.asarray(arm.quads["pink"], float)
        uv = np.array([(1 - a) * (1 - c) * q[0] + a * (1 - c) * q[1] + a * c * q[2] + (1 - a) * c * q[3]
                       for a in np.linspace(0.12, 0.88, 12) for c in np.linspace(0.12, 0.88, 12)])
        xys = arm.cam.on_plane(uv, 0.015)[:, :2]
        others = [np.asarray(p[:2], float) for i, p in enumerate(self.obs.blocks) if i != b]
        radius = 0.07 if self.color(b) == PLUSH else 0.05
        best, gap = None, -1.0
        for xy in xys:
            r = math.hypot(*xy)
            out = xy * (1 + 0.02 / r)          # 2 cm inside the zone: it will be picked from there again
            if r < self.RETURN_MIN_R or not arm.reachable((float(out[0]), float(out[1]))):
                continue
            g = min((float(np.linalg.norm(xy - o)) for o in others), default=1.0)
            if g > radius and g > gap:
                best, gap = xy, g
        return None if best is None else [float(best[0]), float(best[1])]

    def free_slot(self, b: int):
        if self.tracker.colors[b] == PLUSH:
            xy = getattr(self.arm, "plush_slot", None)
            return list(map(float, xy)) if xy is not None and self._free(xy, ignore=b, radius=0.06) else None
        for xy in self.cfg["placement_slots"]:
            used = any(np.hypot(xy[0] - p[0], xy[1] - p[1]) < 0.02 for p in self.placed)
            if not used and self._free(xy, ignore=b):        # 11/30: a look that missed the red in P1 gave P1 again
                return list(map(float, xy))
        return None

    def _in(self, b: int, tray: str) -> bool:
        return b < len(self.tracker) and self.tracker.tray[b] == tray

    def associate(self, items: list) -> tuple:
        blocks, poses = {}, {}
        for it in items:
            b = it["block"]
            if b == self.holding or b in self.delivered_blocks:
                continue
            blocks.setdefault(it["color"], []).append(b)
            poses[b] = {"xy": list(it["xy"]), "yaw": float(it["yaw"]), "color": it["color"], "source": it["source"]}
        return blocks, poses, []

    def reachable(self, xy) -> bool:
        tr = self.tracker
        if any(c == PLUSH and abs(tr.pos[b][0] - xy[0]) < 1e-3 and abs(tr.pos[b][1] - xy[1]) < 1e-3
               for b, c in enumerate(tr.colors)):
            # The plush: its program grasp point inside the orange safe zone (not the block IK at the table). 12/07:
            # always "reachable" before, so one put out 38 cm away failed IK twice instead of being reported; its
            # centre is no test either (a side-lying plush centred outside the zone was taken by the tram inside).
            zone = getattr(self.arm, "zone", None)
            if zone is None:
                return True
            try:
                from agentic_sim.real_plush import grasp_plan
                gx, gy = grasp_plan(self.arm._plush_detection({"x": float(xy[0]), "y": float(xy[1])}),
                                    self.arm.pan_xy)["xyz"][:2]
            except Exception:  # noqa: BLE001 - no detection to plan from: judge the centre
                gx, gy = float(xy[0]), float(xy[1])
            return bool(self.arm.in_zone(zone, gx, gy))
        key = (round(float(xy[0]), 3), round(float(xy[1]), 3))
        if key not in self._reach_cache:
            self._reach_cache[key] = bool(self.arm.reachable(key))
        return self._reach_cache[key]

    def make_obs(self) -> Obs:
        ee = np.asarray(self.arm.ee(), float)
        tr = self.tracker
        blocks = [ee.copy() if b == self.holding else (tr.pos[b] if tr.tray[b] else AWAY) for b in range(len(tr))]
        return Obs(t=time.monotonic() - self.t_origin, ee=ee, qd_max=0.0, jaw=0.0, blocks=blocks,
                   block_yaw=list(tr.yaw), block_speed=[0.0] * len(tr))
