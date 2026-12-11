"""The real arm behind the simulators' task protocol (agentic_sim.task.server_cmds): the chat layer (tools/chat.py,
tools/chat_web.py --backend real) talks to it unchanged.

  session = RealSession(arm, log=print)        # scans the trays once at park (colours for the chat before an order)
  handler = RealHandler(session)               # cmd_task_* + status / pause / resume / scan (+ fake_scene)
  every frame (~30 Hz):  server.poll(); session.step()
"""

from __future__ import annotations

from types import SimpleNamespace

from agentic_sim.task.server_cmds import TaskCommands
from agentic_sim.real_task.executor import RealTaskExecutor, real_task_config
from agentic_sim.real_task.tracker import Tracker


class RealSession:
    def __init__(self, arm, log=print, event_log: str | None = None, task_cfg: str = "configs/task.yaml",
                 standby_after: int | None = None):
        self.arm, self.log, self.event_log, self.task_cfg = arm, log, event_log, task_cfg
        self.standby_after = standby_after
        self.tasks_started = 0
        self.tracker = Tracker()
        self.task = None
        self.paused = False
        self.scene_cfg = {}
        from agentic_sim.real_task.jog import Jog
        self.jog = Jog(arm, log)
        self.scan()

    # ---- what the task commands use -------------------------------------------------------------------
    @property
    def block_color_names(self) -> list:
        return [c for c, t in zip(self.tracker.colors, self.tracker.tray) if t == "storage"]

    def settings(self) -> dict:
        return {"blocks": len(self.block_color_names)}

    def scan(self):
        """D455 look at park. With a task open the executor takes it (look_now: its ledger and the chat follow)."""
        if self.jog.active:
            raise RuntimeError("鍵盤操作中：結束後手臂回停放位再看")
        if self.task is not None:
            self.task.ex.look_now()
            return {"looking": True}
        blocks, clear, reason = self.arm.scan()
        self.tracker.update(blocks)
        self.log(f"D455: storage {self.tracker.counts('storage')}, placement {self.tracker.counts('placement')}"
                 + ("" if clear else f" (unclear: {reason})"))
        t = self.tracker
        placed = [{"color": c, "xy": [round(float(t.pos[i][0]), 4), round(float(t.pos[i][1]), 4)]}
                  for i, c in enumerate(t.colors) if t.tray[i] == "placement"]
        return {"storage": t.counts("storage"), "placement": t.counts("placement"), "clear": clear, "reason": reason,
                "placement_blocks": placed, **self.storage_view()}     # the chat page's tray map

    def storage_view(self) -> dict:
        """The pink tray's blocks as the last look saw them, before any order: the chat resolves 「最左邊那顆」 or
        「全部夾完」 against them (the executor's pick_view once a task is open)."""
        t = self.tracker
        blocks = [{"block": i, "color": c, "xy": [round(float(t.pos[i][0]), 4), round(float(t.pos[i][1]), 4)],
                   "reachable": c == "plush" or bool(self.arm.reachable((float(t.pos[i][0]), float(t.pos[i][1]))))}
                  for i, c in enumerate(t.colors) if t.tray[i] == "storage"]
        return {"storage_blocks": blocks, "pan_xy": [float(x) for x in self.arm.pan_xy],
                "capacity": len(self.arm.slots)}

    def task_log(self) -> str | None:
        """The event log of the task about to start: the server's file for the first, then -2, -3, ... (the executor
        opens its log for writing, so a restart from the chat page wrote over the round before it; Thor 12/01)."""
        if not self.event_log or self.tasks_started <= 1:
            return self.event_log
        stem, dot, ext = self.event_log.rpartition(".")
        return f"{stem}-{self.tasks_started}.{ext}" if dot else f"{self.event_log}-{self.tasks_started}"

    def start_task(self):
        self.tasks_started += 1
        ex = RealTaskExecutor(self.arm, self.tracker, real_task_config(self.arm, self.task_cfg, self.standby_after),
                              log=self.log, event_log=self.task_log())
        ex.hooks.append(lambda e: e["kind"] == "block_removed" and self.tracker.remove(e["block"]))
        ex.seed_placement()
        self.task = SimpleNamespace(ex=ex)
        self.log("task started (real arm)")

    def busy(self) -> bool:
        return self.jog.active or (self.task is not None and self.task.ex.skill is not None)

    def stop_task(self):
        """Forget the task (ledger, events); the chat's 重新開始. Only with the arm idle: a running routine would go on."""
        # A look (camera only, the arm still) may be dropped: 12/08 finals venue, waiting for a restock the executor
        # looks every few seconds, a look was always running and 重新開始 was refused for 10 minutes. Its thread ends
        # on its own; the next task's first look retries while the D455 is still open.
        running = self.task.ex.skill if self.task is not None else None
        if self.jog.active or (running is not None and getattr(running, "name", "") != "observe"):
            raise RuntimeError("手臂正在動作，等它做完再重新開始")
        if self.task is not None:
            self.task.ex.close()
        self.task = None

    def step(self):
        if self.jog.active:                  # the keyboard has the arm (the chat page's 鍵盤操作)
            return
        if self.task is not None and not self.paused:
            ex = self.task.ex
            ex.step(ex.make_obs())

    def pause(self):
        self.paused = True
        self.arm.pause()

    def resume(self):
        self.paused = False
        self.arm.resume()


class RealHandler(TaskCommands):
    def __init__(self, session: RealSession, fake: bool = False):
        self.session, self.fake, self.job = session, fake, None

    def _require_session(self):
        return self.session

    def _job_running(self) -> bool:
        return False

    def cmd_status(self):
        s = self.session
        return {"backend": "real" + ("-fake" if self.fake else ""), "experiment": "real-right", "options": None,
                "paused": s.paused, "task": s.task is not None}

    def cmd_pause(self):
        self.session.pause()
        return {}

    def cmd_resume(self):
        self.session.resume()
        return {}

    def cmd_scan(self):
        return self.session.scan()

    def cmd_layout(self):
        return self.session.arm.layout()

    # ---- keyboard operation (the chat page's 鍵盤操作; agentic_sim.real_task.jog) ----------------------------
    def _no_jog(self):
        if self.session.jog.active:
            raise RuntimeError("鍵盤操作中：先結束（手臂回停放位）再下單")

    def cmd_task_order(self, counts, mode="total", request_id=None, pick=None):
        self._no_jog()
        return super().cmd_task_order(counts, mode, request_id, pick)

    def cmd_task_answer(self, **args):
        self._no_jog()
        return super().cmd_task_answer(**args)

    def cmd_jog_start(self):
        s = self.session
        if s.task is not None and s.task.ex.skill is not None:
            raise RuntimeError("手臂正在做任務，等它做完")
        s.jog.start()
        return s.jog.state()

    def cmd_jog_move(self, dx=0, dy=0, dz=0, dyaw=0):
        self.session.jog.move(dx, dy, dz, dyaw)
        return self.session.jog.state()

    def cmd_jog_hold(self, vx=0, vy=0, vz=0, vyaw=0):
        self.session.jog.hold(vx, vy, vz, vyaw)
        return self.session.jog.state()

    def cmd_jog_release(self):
        self.session.jog.release()
        return self.session.jog.state()

    def cmd_jog_grip(self, open):          # noqa: A002  (the protocol's argument name)
        self.session.jog.grip(bool(open))
        return self.session.jog.state()

    def cmd_jog_end(self):
        s = self.session
        s.jog.end()
        if s.task is not None and s.task.ex.inventory is not None:
            s.task.ex.inventory["stale"] = True          # blocks may have moved: the next choice looks again
        return s.jog.state()

    def cmd_jog_state(self):
        return self.session.jog.state()

    def cmd_task_continue(self, request_id=None):
        """The operator is done at the standby point (e.g. took the shortage colour away)."""
        s = self.session
        if s.task is None or not s.task.ex.waiting_operator:
            raise RuntimeError("the arm is not waiting for the operator")
        s.task.ex.operator_continue()
        return {"continued": True}

    def cmd_fake_scene(self, op, color, xy=None):
        """--fake only: the operator takes a block away (op remove) or puts one in the pink tray (op add, xy m)."""
        if not self.fake:
            raise RuntimeError("fake_scene is for the simulated table only")
        if op == "remove":
            return {"removed": self.session.arm.remove(color)}
        if op == "add":
            self.session.arm.add(color, xy or (0.25, 0.15))
            return {"added": color}
        raise ValueError("op is remove or add")
