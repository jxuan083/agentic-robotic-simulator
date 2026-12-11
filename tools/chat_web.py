#!/usr/bin/env python3
"""Chat web page: the Traditional Chinese chat (tools/chat.py, tools/chat_window.py) in a browser, with progress lines,
quick replies to the open question, pause / resume and voice input. Same agent and rules as the Tk window.

  uv run tools/chat_web.py --backend mujoco [--load --experiment lab_20261120 --block-colors red,red,blue] [--port 8765]
  open http://127.0.0.1:8765

Standard library only (http.server + server-sent events); the page is tools/chat_web/index.html, no CDN (the venue
may have no network). Voice: the page records while the mic button is held and posts the audio to /api/stt, which
uses faster-whisper when it is installed (`--stt-model small`); without it the page falls back to the browser's
speech recognition when the browser has one. Recognised text goes into the input box and is sent only by the user.

Answer binding works as in the Tk window (agentic_sim.chat.display_binding), but on the page: the page remembers the
question id it displayed when the input box went from empty to non-empty and sends it with the line (`shown`), plus
the id displayed now (`on_screen`, what the user has seen). Pause / resume are the simulator panel's buttons
(`pause` / `resume`); the chat itself still never drives or stops the arm.

Tools (TOOLS): 「/」 in the input box or the button left of it lists them, like a coding agent's slash commands. A run
tool is done by the program at once, without the model (progress, a D455 look, continue after the finals standby,
pause / resume, end and park on the real arm after a second confirmation); an insert tool puts an example sentence
into the input box to edit and send.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from agentic_sim.chat.agent import ChatAgent  # noqa: E402
from agentic_sim.chat.llm import LLMError, OpenAICompatLLM  # noqa: E402
from agentic_sim.chat.zh import report_line  # noqa: E402
from agentic_sim.config import load  # noqa: E402
from agentic_sim.server.client import RemoteError  # noqa: E402

PAGE = os.path.join(ROOT, "tools", "chat_web", "index.html")
LINK_ERRORS = (RemoteError, ConnectionError, OSError, TimeoutError)

# message kinds also written to the conversation log (--chat-log): what was said and what the page answered
KEPT = ("user", "lines", "tool", "question", "fatal")

# quick replies for the open question: option -> what the user would say (sent through the model like typed text)
QUICK = {"return": "放回去", "deliver": "照樣送出", "wait": "等補料", "reduce": "不用補了", "hold": "停住等我取下",
         "removed": "取下了", "cleared": "不是手，繼續"}


# The page's tool list (「/」 in the input box, or the button left of it), like a coding agent's slash commands.
# run: done at once by the program, no model (confirm: the page asks once more first); insert: an example sentence
# goes into the input box to edit and send (it then goes through the model like typed text). real: real arm only.
TOOLS = [
    {"name": "status", "label": "進度", "kind": "run", "desc": "需求、已交付、相機最近一次看到的米盤和粉盤"},
    {"name": "look", "label": "看桌面", "kind": "run", "real": True,
     "desc": "手臂在停放位時用 D455 重看粉盤和米盤（重新擺放後用）"},
    {"name": "reset", "label": "重新開始", "kind": "run", "real": True,
     "confirm": "清空這一輪的需求和交付紀錄，D455 重看桌面；米盤上的方塊不會被搬動。確定？",
     "desc": "清空帳本、重看桌面，從頭下單（手臂沒在動時）"},
    {"name": "continue", "label": "繼續（待命後）", "kind": "run", "real": True,
     "desc": "送完指定顆數、手臂待命時：操作者處理完，繼續任務（和終端按 c 相同）"},
    {"name": "jog", "label": "鍵盤操作", "kind": "run", "real": True,
     "confirm": "手臂會從停放位走到起姿，之後用鍵盤移動夾爪（W/S 前後、A/D 左右、R/F 上下、Q/E 轉腕、O/C 張閉）。"
                "按「結束」自動回停放位。開始前確認工作區淨空，有人可以隨時按暫停。確定？",
     "desc": "用鍵盤移動夾爪、張閉；結束時自動回停放位"},
    {"name": "pause", "label": "暫停手臂", "kind": "run", "desc": "手臂停在原處（和頂列按鈕相同）"},
    {"name": "resume", "label": "繼續手臂", "kind": "run", "desc": "暫停後接著做"},
    {"name": "order", "label": "下單（方塊，程式夾取）", "kind": "insert", "text": "我要兩顆紅色、一顆藍色，藍色先放",
     "desc": "顏色和數量；可以說哪個先放"},
    {"name": "pick", "label": "指定哪一顆", "kind": "insert", "text": "我要最左邊那顆藍色", "needs": "pick_by_position",
     "desc": "左上、右下、最左、最右、最遠、最近"},
    {"name": "plush", "label": "柴犬玩偶", "kind": "insert", "text": "幫我把柴犬放到米盤", "needs": "plush",
     "desc": "玩偶放進米盤的玩偶格"},
    {"name": "help", "label": "說明", "kind": "run", "desc": "可以怎麼說、有哪些工具"},
    {"name": "park", "label": "結束並停放", "kind": "run", "real": True,
     "confirm": "手臂做完目前的動作後回停放位，到伺服器終端確認支撐後關扭力；伺服器會結束，聊天也會斷線。確定？",
     "desc": "結束實機伺服器（和終端按 q 相同）"},
]


# typed phrases the program handles itself, before the model (the model cannot look or start over)
ROUTE = [("reset", re.compile(r"重新開始|重下單|重新(下|訂)(訂)?單|重訂|新(的)?訂單|重來|從頭開始|清空(帳本|需求|訂單)")),
         ("look", re.compile(r"看(一下|一看|看)?(桌面|桌子|盤子|托盤|粉盤|米盤)|重新看|再看一次|重看|掃描|重掃|"
                             r"(米盤|粉盤|桌上|桌面|盤子|托盤|備料盤|放置盤).{0,3}(有什麼|有哪些|有幾|剩|還有)"))]


def route(text: str, tools: list) -> str | None:
    names = {t["name"] for t in tools}
    return next((name for name, rx in ROUTE if name in names and rx.search(text)), None)


def tools_for(backend: str, cfg: dict) -> list:
    has = {"pick_by_position": bool(cfg.get("pick_by_position")), "plush": "plush" in (cfg.get("colors") or {})}
    return [{k: v for k, v in t.items() if k not in ("real", "needs")} for t in TOOLS
            if (backend == "real" or not t.get("real")) and has.get(t.get("needs"), True)]


def tag(line: str) -> str:
    if line.startswith("[進度]"):
        return "progress"
    if line.startswith("[系統]"):
        return "system"
    return "error" if line.startswith("錯誤") else "agent"


def quick_replies(q: dict | None, words) -> list:
    if not q:
        return []
    if q.get("kind") == "shortage" and set(q.get("missing") or {}) == {"plush"}:
        return [QUICK["wait"]] if "wait" in q.get("options", []) else []     # 12/07: no colour swap for the toy
    out = [QUICK[o] for o in q.get("options", []) if o in QUICK]
    if "substitute" in q.get("options", []):
        # 「換成」: Qwen3.5-9B Q4 reads 「改成黃色」 under a shortage question as an order change (11/30, 0/4)
        out += [f"換成{words.color(c)}" for c in q.get("substitute_candidates") or []]
    return out


class WebChat:
    """Everything except HTTP: the agents, the message log the pages read, one turn at a time.

    call(name) -> a callable call(cmd, **args) to the simulator server for that client name. Messages are appended to
    `log` (each with `seq`); pages read them from any seq on, so a reloaded page gets the whole conversation again."""

    def __init__(self, call, llm, cfg: dict, backend: str = "mujoco", log_path: str | None = None):
        self.cfg, self.llm, self.backend = cfg, llm, backend
        self.log_path = log_path       # what was said and shown, one JSON line each (None: not kept)
        self.log_lock = threading.Lock()
        self.tools = tools_for(backend, cfg)
        self.control_lock = threading.Lock()     # page buttons and tools share the control link
        self.agent = ChatAgent(call("chat-web"), llm, cfg)
        self.reporter = ChatAgent(call("chat-web-reports"), llm, cfg)
        self.control = call("chat-web-control")
        self.log: list = []
        self.cv = threading.Condition()
        self.busy = False
        self.question = None          # (text, id, quick replies) shown in the question card
        self.scene = None             # storage blocks for the page's map (task state storage_blocks)
        self.board = None             # the order board of 展示模式: per colour wanted / delivered, what the arm does now
        self.layout = None            # the real arm: trays, slots, safe zone (to scale on the map)
        self.conn = True

    # ---- message log ------------------------------------------------------------------------------
    def put(self, kind: str, **data):
        with self.cv:
            self.log.append({"seq": len(self.log), "kind": kind, **data})
            self.cv.notify_all()
        if kind in KEPT:
            self.keep({"seq": len(self.log) - 1, "kind": kind, **data})

    def keep(self, rec: dict):
        """Append one record to the conversation log with the wall clock: the user's words and the page's replies
        were only on screen before (12/05: the evidence for the slides needed the exact words of a round)."""
        if not self.log_path:
            return
        line = json.dumps({"wall": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}, ensure_ascii=False, default=str)
        with self.log_lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def since(self, seq: int, wait: float = 15.0) -> list:
        with self.cv:
            if seq >= len(self.log):
                self.cv.wait(wait)
            return self.log[seq:]

    def lines(self, lines, qid=...):
        if lines:
            self.put("lines", lines=[{"text": x, "tag": tag(x)} for x in lines],
                     **({} if qid is ... else {"qid": qid}))

    # ---- simulator side ---------------------------------------------------------------------------
    def connect(self):
        """Report cursor first, then the question the task already waits on (its event is before the cursor)."""
        self.reporter.events_seen = self.reporter.call("task_events").get("next", 0)
        if self.backend == "real":
            try:
                self.layout = self._control("layout")
            except Exception:  # noqa: BLE001  (an older server: the map falls back to the blocks only)
                self.layout = None
        shown = [f"[系統] {x}" for x in self.agent.show_open_question()]
        self.reporter.q_shown = self.agent.q_shown
        self.lines(shown, self.agent.q_shown if shown else ...)

    def pump(self):
        before = self.reporter.q_shown
        lines = [report_line(x) for x in self.reporter.poll_reports()]
        after = self.reporter.q_shown
        self.lines(lines, after if after != before else ...)
        st = self.reporter.state()
        qn = st.get("question")
        scene = self.scene if not st.get("active") else None     # before a task: the last 看桌面 look
        if "storage_blocks" in st and not st["storage_blocks"] and self.scene and st.get("skill"):
            scene = self.scene                    # an order's first look (no blocks yet): keep the last map
        elif "storage_blocks" in st:
            sk = st.get("skill") or {}            # (an order's first look: keep the last map until it is done)
            scene = self._scene(st["storage_blocks"], st.get("pick_frame"), st.get("pan_xy"), st.get("placement"),
                                sk.get("block") if sk.get("name") == "pick" else None, st.get("skipped_blocks"),
                                st.get("slots"), st.get("placement_blocks"))
        if scene != self.scene:
            self.scene = scene
            self.put("scene", scene=scene)
        board = self._board(st)
        if board != self.board:
            self.board = board
            self.put("board", board=board)
        card = (self.reporter.words.question(qn), qn["id"], quick_replies(qn, self.reporter.words)) if qn else None
        if card != self.question:
            self.question = card
            self.put("question", text=card[0] if card else None, qid=card[1] if card else None,
                     quick=card[2] if card else [])

    def _board(self, st: dict) -> dict | None:
        """The order at a glance (the page's 展示模式, 12/03: the judges watch the same screen): each colour wanted and
        delivered, and what the arm does now. None before the first order."""
        if not st.get("active"):
            return None
        w = self.reporter.words
        led = st.get("ledger") or {}
        target, got = led.get("target") or {}, led.get("delivered") or {}
        rows = [{"color": c, "name": w.color(c), "n": int(n), "got": int(got.get(c, 0))} for c, n in target.items() if n]
        rows += [{"color": c, "name": w.color(c), "n": 0, "got": int(n)} for c, n in got.items() if n and not target.get(c)]
        sk = st.get("skill") or {}
        return {"rows": rows, "state": st.get("state"), "done": bool(led.get("done")), "revision": led.get("revision"),
                "skill": sk.get("name"), "purpose": sk.get("purpose"), "nth": sk.get("nth"),
                "color": w.color(sk["color"]) if sk.get("color") else "", "question": bool(st.get("question"))}

    def _scene(self, blocks, frame, pan, placement, target=None, skipped=None, slots=None, placed=None) -> dict:
        w = self.reporter.words
        blocks = list(blocks) + [dict(b, reachable=True, skipped=True) for b in skipped or []]
        slot_list = [dict(s, short=w.short(s["color"]) if s.get("color") not in (None, "placed") else "")
                     for s in slots or []]
        return {"blocks": blocks, "frame": frame, "pan": pan, "target": target, "slots": slot_list,
                "layout": self.layout, "placed": list(placed or []),
                "placement": {w.color(c): n for c, n in (placement or {}).items() if n},
                "names": {c: w.color(c) for c in {b["color"] for b in list(blocks) + list(placed or [])}},
                "short": {c: w.short(c) for c in {b["color"] for b in list(blocks) + list(placed or [])}}}

    def run_polling(self, stop: threading.Event):
        while not stop.is_set():
            try:
                self.pump()
                if not self.conn:
                    self.conn = True
                    self.put("conn", ok=True)
            except LINK_ERRORS:
                if self.conn:
                    self.conn = False
                    self.put("conn", ok=False)
            stop.wait(float(self.cfg.get("poll_s", 0.25)))

    # ---- one user turn ---------------------------------------------------------------------------------
    def send(self, text: str, shown, on_screen) -> bool:
        """Start one turn; False while the previous one is still running. `on_screen`: the question the page shows
        now (the user has seen it); `shown`: the one displayed when this line was started (the answer's binding)."""
        text = (text or "").strip()
        if not text:
            return True
        with self.cv:
            if self.busy:
                return False
            self.busy = True
        if on_screen is not None:
            self.agent.q_shown = on_screen
        self.put("user", text=text)
        name = route(text, self.tools)
        if name:                  # 「看一下桌面」「重新開始」: the program does it (the model would only pretend)
            threading.Thread(target=self._tool, args=(name,), daemon=True).start()
        else:
            threading.Thread(target=self._turn, args=(text, shown), daemon=True).start()
        return True

    def _turn(self, text, shown):
        try:
            replies = self.agent.handle(text, shown=shown)
            if self.agent.transcript:   # the model's intent and the command it sent, next to the words
                self.keep({"kind": "turn", "record": self.agent.transcript[-1]})
            self.lines(replies, self.agent.q_shown)
            self.put_usage()
        except LINK_ERRORS as e:
            self.lines([f"錯誤：{e}"])
        finally:
            with self.cv:
                self.busy = False
            self.put("idle")

    def _control(self, cmd: str, **args):
        with self.control_lock:
            return self.control(cmd, **args)

    # ---- tools (the page's 「/」 list) --------------------------------------------------------------------
    def tool(self, name: str) -> dict:
        """Run one `run` tool now (pause / resume answer at once; the others one at a time, like a turn)."""
        t = next((t for t in self.tools if t["name"] == name and t["kind"] == "run"), None)
        if t is None:
            return {"ok": False, "error": f"沒有這個工具：{name}"}
        if name in ("pause", "resume"):
            return self.simulator(name)
        with self.cv:
            if self.busy:
                return {"ok": False, "error": "上一句還在處理"}
            self.busy = True
        self.put("tool", name=name, label=t["label"])
        threading.Thread(target=self._tool, args=(name,), daemon=True).start()
        return {"ok": True}

    def _tool(self, name: str):
        try:
            self.lines(self.run_tool(name))
        except RemoteError as e:
            self.lines([f"[系統] 沒有執行：{e}"])
        except LINK_ERRORS as e:
            self.lines([f"錯誤：{e}"])
        finally:
            with self.cv:
                self.busy = False
            self.put("idle")

    def run_tool(self, name: str) -> list:
        w = self.agent.words
        if name == "status":
            st = self._control("task_state")
            return [w.status(st)]
        if name == "look":
            try:
                r = self._control("scan")
            except RemoteError as e:  # the arm is moving / waiting: say what the last look saw, and that it is old
                st = self._control("task_state")
                return [f"現在不能重看（{e}）。" + (w.trays(st) or "")]
            if r.get("looking"):      # a task is open: the executor looks; wait for it, then say what it saw
                end = time.monotonic() + 15.0
                n0 = self._control("task_state").get("events", 0)
                while time.monotonic() < end:
                    time.sleep(0.3)
                    st = self._control("task_state")
                    if st.get("events", 0) > n0 and st.get("skill") is None:
                        return ["D455 剛看到：" + w.trays(st).replace("相機最近一次看到：", "")]
                return ["[系統] D455 還在看，結果會更新在桌面俯視圖。"]
            if "storage_blocks" in r:
                self.scene = self._scene(r["storage_blocks"], self.cfg.get("pick_frame"), r.get("pan_xy"),
                                         r.get("placement"), placed=r.get("placement_blocks"))
                self.put("scene", scene=self.scene)
            seen = f"D455 剛看到：粉盤 {w.counts(r.get('storage'))}，米盤 {w.counts(r.get('placement'))}。"
            return [seen + ("" if r.get("clear", True) else f"（看不清：{r.get('reason')}）")]
        if name == "continue":
            try:
                self._control("task_continue")
            except RemoteError:
                st = self._control("task_state")
                if st.get("active") and st.get("state") == "waiting" and (st.get("ledger") or {}).get("need"):
                    return ["手臂不是在待命，是在等補料，不用按繼續。" + w.status(st)]
                return ["手臂沒有在待命，不用繼續。"]
            return ["[系統] 好的，手臂重新看備料盤後繼續。"]
        if name == "reset":
            self._control("task_stop")
            r = self._control("scan")
            for a in (self.agent, self.reporter):          # a new ledger: its events start again at 0
                a.events_seen, a.q_shown, a.followup, a.need_choice = 0, None, None, None
                a.history, a.prev_text = [], ""
            self.question = None
            self.put("question", text=None, qid=None, quick=[])
            self.scene = self._scene(r.get("storage_blocks") or [], self.cfg.get("pick_frame"), r.get("pan_xy"),
                                     r.get("placement"), placed=r.get("placement_blocks"))
            self.put("scene", scene=self.scene)
            return [f"[系統] 重新開始：訂單清空。D455 看到：粉盤 {w.counts(r.get('storage'))}，"
                    f"米盤 {w.counts(r.get('placement'))}。可以下單了。"]
        if name == "jog":
            self._control("jog_start")
            self.put("jog", active=True)
            return ["[系統] 鍵盤操作：手臂從停放位走到起姿。到了之後用下方面板的按鍵移動；按「結束」回停放位。"]
        if name == "park":
            self._control("shutdown")
            return ["[系統] 伺服器收到結束：手臂做完目前的動作後回停放位。請到伺服器終端確認支撐，扭力會關掉。"]
        if name == "help":
            run = "、".join(t["label"] for t in self.tools if t["kind"] == "run" and t["name"] != "help")
            say = "；".join(f"「{t['text']}」" for t in self.tools if t["kind"] == "insert")
            return [f"可以直接說：{say}；也可以問「現在做到哪？」「米盤上有什麼？」。",
                    f"工具（輸入框左邊的夾爪按鈕，或在輸入框打 /）：{run}。"]
        raise ValueError(name)

    def put_usage(self):
        """The last model call: tokens in / out, speed and the share of the context window (shown under the box).
        Each turn sends the system prompt, the last history_turns turns and the task state, so it does not grow."""
        rec = self.agent.transcript[-1] if self.agent.transcript else {}
        a = (rec.get("attempts") or [{}])[-1]
        u = a.get("usage") or {}
        if u.get("prompt_tokens") is None:
            return
        if not hasattr(self, "ctx"):
            self.ctx = getattr(self.llm, "context_size", lambda: None)()
        self.put("usage", prompt=u["prompt_tokens"], completion=u.get("completion_tokens"), tps=u.get("tokens_per_s"),
                 ctx=self.ctx, latency=a.get("latency_s"), history=len(self.agent.history) // 2,
                 history_max=int(self.cfg.get("history_turns", 6)))

    def jog(self, op: str, args: dict) -> dict:
        """The page's keyboard panel: move / grip / end / state -> the server's jog_* (one step at a time)."""
        if op not in ("move", "hold", "release", "grip", "end", "state"):
            return {"ok": False, "error": f"unknown jog op {op}"}
        try:
            st = self._control("jog_" + op, **args)
        except RemoteError as e:
            return {"ok": False, "error": str(e).split(": ", 1)[-1]}
        except LINK_ERRORS as e:
            return {"ok": False, "error": f"連不上伺服器：{e}"}
        if op == "end":
            self.lines(["[系統] 鍵盤操作結束：手臂回起姿，再沿路線回停放位。"])
        return {"ok": True, **st}

    def simulator(self, cmd: str) -> dict:
        """pause / resume: the simulator panel's buttons."""
        try:
            r = self._control(cmd)
        except LINK_ERRORS as e:
            return {"ok": False, "error": str(e)}
        if isinstance(r, dict) and r.get("error"):
            return {"ok": False, "error": r["error"]}
        self.put("paused", paused=cmd == "pause")
        return {"ok": True}


class Stt:
    """faster-whisper on the audio the page recorded (optional; the page falls back to the browser's recogniser)."""

    def __init__(self, model: str | None, device: str):
        self.model_name, self.device, self.model, self.error = model, device, None, None
        self.lock = threading.Lock()
        if model:
            try:
                import faster_whisper  # noqa: F401
            except ImportError:
                self.error = "faster-whisper 沒有安裝（uv pip install faster-whisper）"
                self.model_name = None

    @property
    def available(self) -> bool:
        return self.model_name is not None

    def transcribe(self, audio: bytes, suffix: str) -> str:
        with self.lock:
            if self.model is None:
                from faster_whisper import WhisperModel
                self.model = WhisperModel(self.model_name, device=self.device,
                                          compute_type="int8" if self.device == "cpu" else "float16")
            with tempfile.NamedTemporaryFile(suffix=suffix) as f:
                f.write(audio)
                f.flush()
                segs, _ = self.model.transcribe(f.name, language="zh", vad_filter=True,
                                                initial_prompt="以下是繁體中文：我要兩顆紅色、一顆藍色，藍色先放。")
                return "".join(s.text for s in segs).strip()


def handler(app_ref: dict, stt: Stt, wrist=None):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):   # quiet
            pass

        def _json(self, code: int, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                with open(PAGE, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/info":
                self._json(200, {"stt": stt.available, "stt_error": stt.error, "wrist": wrist is not None})
            elif path == "/api/wrist/status":
                self._json(200, wrist.status() if wrist else {"connected": False, "reason": "這個後端沒有腕部相機"})
            elif path == "/api/wrist.mjpg" and wrist is not None:
                self._wrist()
            elif path == "/api/tools":
                app = app_ref["app"]
                self._json(200, {"tools": app.tools if app else []})
            elif path == "/api/events":
                self._events()
            else:
                self._json(404, {"error": "not found"})

        def _wrist(self):
            """The wrist camera as multipart MJPEG (an <img> shows it); ends when the page drops the image."""
            frames = wrist.frames()
            try:
                first = next(frames)
            except RuntimeError as e:
                self._json(503, {"error": str(e)})
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                jpg = first
                while True:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    self.wfile.flush()
                    jpg = next(frames)
            except (BrokenPipeError, ConnectionResetError, RuntimeError, StopIteration):
                pass
            finally:
                frames.close()
                self.close_connection = True

        def _events(self):
            """Server-sent events: every message from Last-Event-ID (or 0) on; reloading the page replays all."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            seq = int(self.headers.get("Last-Event-ID", -1)) + 1
            try:
                while True:
                    app = app_ref["app"]
                    msgs = app.since(seq) if app else (time.sleep(0.5) or [])
                    msgs = msgs or ([] if app else app_ref["boot"][seq:])
                    for m in msgs:
                        self.wfile.write(f"id: {m['seq']}\ndata: {json.dumps(m, ensure_ascii=False)}\n\n".encode())
                        seq = m["seq"] + 1
                    if not msgs:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            app = app_ref["app"]
            if path == "/api/stt":
                if not stt.available:
                    return self._json(501, {"error": stt.error or "沒有啟用語音辨識（--stt-model）"})
                ctype = self.headers.get("Content-Type", "")
                suffix = ".webm" if "webm" in ctype else ".ogg" if "ogg" in ctype else ".mp4" if "mp4" in ctype else ".wav"
                try:
                    return self._json(200, {"text": stt.transcribe(self._body(), suffix)})
                except Exception as e:  # noqa: BLE001
                    return self._json(500, {"error": f"語音辨識失敗：{e}"})
            if app is None:
                return self._json(503, {"error": "還在啟動"})
            try:
                req = json.loads(self._body() or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "bad json"})
            if path == "/api/send":
                ok = app.send(req.get("text", ""), req.get("shown"), req.get("on_screen"))
                return self._json(200 if ok else 409, {"ok": ok})
            if path in ("/api/pause", "/api/resume"):
                return self._json(200, app.simulator(path.rsplit("/", 1)[1]))
            if path == "/api/jog":
                op = str(req.pop("op", ""))
                return self._json(200, app.jog(op, req))
            if path == "/api/tool":
                return self._json(200, app.tool(str(req.get("name", ""))))
            self._json(404, {"error": "not found"})

    return H


class Boot:
    """Messages before the agents exist (start-up status, fatal errors), with the same seq numbering as WebChat."""

    def __init__(self, app_ref: dict):
        self.ref = app_ref

    def put(self, kind: str, **data):
        b = self.ref["boot"]
        b.append({"seq": len(b), "kind": kind, **data})


def start(a, cfg: dict, app_ref: dict, stop: threading.Event):
    from chat import Link, versions
    boot = Boot(app_ref)
    boot.put("status", text="連線中…")
    try:
        llm = OpenAICompatLLM.from_cfg(cfg["llm"])
        llm.models()
    except LLMError as e:
        boot.put("fatal", text=f"模型服務沒有回應：{e}\n先啟動模型服務（tools/lab.py 會自動啟動）")
        return
    from agentic_sim.server.client import SimClient
    waited = False
    while True:     # 12/04: started before the task-server was up (its y), the page stopped at Connection refused
        try:
            probe = SimClient.for_backend(a.backend, name="chat-web-probe", timeout=10.0)
            probe.connect()
            probe.close()
            break
        except ConnectionRefusedError:
            if not waited:
                boot.put("status", text="等待模擬器／task-server 啟動（實機：在 task-server 按 y）…")
                waited = True
            if stop.wait(2.0):
                return
        except LINK_ERRORS as e:
            boot.put("fatal", text=f"連不上模擬器（{a.backend}）：{e}")
            return
    try:
        if a.load:
            colors = a.block_colors.split(",") if a.block_colors else None
            opts = {"block_colors": colors, "blocks": len(colors)} if colors else {}
            Link(a.backend, "chat-web-load")("load_experiment", name=a.experiment, options=opts)
        log_path = None
        if a.chat_log:
            os.makedirs(a.chat_log, exist_ok=True)
            log_path = os.path.join(a.chat_log, f"chat-{a.backend}-{time.strftime('%y%m%d-%H%M%S')}.jsonl")
        app = WebChat(lambda name: Link(a.backend, name), llm, cfg, a.backend, log_path)
        app.log = list(app_ref["boot"])          # keep the start-up messages and their seq numbers
        if a.load:
            app.lines([f"[系統] 已載入 {a.experiment}：{a.block_colors or '預設積木'}"])
        app.put("status", text="準備模型中…")
        dt = app.agent.warmup()
        info = versions(llm, app.agent.call)
        app_ref["app"] = app
        app.connect()
        app.put("status", text=f"模擬器 {info['engine']}｜模型 {info['model']}（{info['model_server']}，暖機 {dt:.0f} 秒）")
        app.put("ready")
        if a.backend == "real":          # the map from the start (12/02: empty until 看桌面 was pressed)
            try:
                app.lines(app._tool("look"))
            except Exception as e:  # noqa: BLE001  (the arm is busy: the next look draws it)
                app.lines([f"[系統] 還沒看桌面（{e}）。需要時說「看一下桌面」。"])
    except LINK_ERRORS as e:
        boot.put("fatal", text=f"連不上模擬器（{a.backend}）：{e}")
        return
    if log_path:
        print(f"對話紀錄：{os.path.relpath(log_path, ROOT)}", flush=True)
    app.run_polling(stop)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["isaac", "mujoco", "real"], required=True)
    ap.add_argument("--config", default="configs/chat.yaml")
    ap.add_argument("--load", action="store_true", help="(re)load the experiment first (fresh scene, no task)")
    ap.add_argument("--experiment", default="lab_20261120")
    ap.add_argument("--block-colors", default=None, help="with --load: colour name per block, comma-separated")
    ap.add_argument("--base-url", default=None, help="model service URL (default: configs/chat.yaml llm.base_url)")
    ap.add_argument("--model", default=None, help="served model name (default: configs/chat.yaml llm.model)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to open the page from another device on the LAN")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--stt-model", default=None, help="faster-whisper model for voice input (e.g. small, medium)")
    ap.add_argument("--stt-device", default="cpu", help="cpu (default: keeps the GPU for the simulator) or cuda")
    ap.add_argument("--wrist-dev", default=None, help="real arm: the wrist camera (v4l2 device) for the page's 腕部相機 view")
    ap.add_argument("--wrist-wb", type=int, default=None,
                    help="fixed white balance (K) of the wrist camera; default auto (a fixed 4600 K turned the desk cyan)")
    ap.add_argument("--chat-log", default="outputs/chat_log",
                    help="directory for the conversation log (chat-<backend>-<time>.jsonl); empty to keep none")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    cfg = load(a.config)
    if a.backend == "real":
        # REAL_NO_RETURN=1 (the finals rule): a held block is delivered or held until taken off, so the model must know
        # the hold / removed answers. Free questions about the trays are answered either way (tools/chat_eval.py --finals)
        cfg.update(no_return=os.environ.get("REAL_NO_RETURN", "0") == "1", free_chat=True)   # 1: the finals rule
    if a.base_url:
        cfg["llm"]["base_url"] = a.base_url
    if a.model:
        cfg["llm"]["model"] = a.model
    app_ref = {"app": None, "boot": []}
    stop = threading.Event()
    threading.Thread(target=start, args=(a, cfg, app_ref, stop), daemon=True).start()
    wrist = None
    if a.wrist_dev and a.backend == "real":
        from agentic_sim.chat.wristcam import WristCam
        wrist = WristCam(a.wrist_dev, wb=a.wrist_wb)
    srv = ThreadingHTTPServer((a.host, a.port), handler(app_ref, Stt(a.stt_model, a.stt_device), wrist))
    srv.daemon_threads = True
    print(f"聊天頁面：http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
