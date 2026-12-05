"""Chat web page (tools/chat_web.py): the same agent through the page's message log and HTTP endpoints, on the fake
world of the task tests (no simulator, no model service)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, HERE)

from agentic_sim.chat.llm import ReplayLLM  # noqa: E402
from chat_web import Stt, WebChat, handler, quick_replies  # noqa: E402
from test_chat import CFG, W, FakeServer, I, run_until  # noqa: E402
from test_task import FakeWorld  # noqa: E402


def wait_idle(app, timeout=10.0):
    end = time.monotonic() + timeout
    while app.busy and time.monotonic() < end:
        time.sleep(0.01)
    assert not app.busy


def texts(app, kind=None):
    out = []
    for m in app.log:
        if m["kind"] == "lines":
            out += [l["text"] for l in m["lines"] if kind is None or l["tag"] == kind]
    return out


def make(colors, replies, log_path=None):
    w = FakeWorld(colors)
    srv = FakeServer(w)
    app = WebChat(lambda name: srv, ReplayLLM(replies), CFG, log_path=log_path)
    app.connect()
    return w, app


def test_quick_replies_follow_the_question_options():
    q = {"options": ["substitute", "wait"], "substitute_candidates": ["yellow"]}
    assert quick_replies(q, W) == ["等補料", "換成黃色"]
    assert quick_replies({"options": ["return", "place_at", "deliver"]}, W) == ["放回去", "照樣送出"]
    assert quick_replies(None, W) == []


def test_hold_return_through_the_page_log(tmp_path):
    log = tmp_path / "chat.jsonl"
    w, app = make(["red", "red", "red", "blue", "blue", "yellow"],
                  {"我要三顆紅色": I("order_total", [("red", 3)]),
                   "總共一紅兩藍": I("order_total", [("red", 1), ("blue", 2)]),
                   "放回去": I("answer", question_id=1, choice="return")}, log_path=str(log))
    assert app.send("我要三顆紅色", None, None)
    wait_idle(app)
    run_until(w, lambda w: w.ex.skill is not None and w.ex.skill.name == "place" and w.ex.skill.params["nth"] == 2
              and w.ex.skill.phase == "transport")
    app.pump()
    assert "[進度] 正在夾取第二顆紅色積木…" in texts(app, "progress")
    app.send("總共一紅兩藍", None, None)
    wait_idle(app)
    run_until(w, lambda w: w.ex.question is not None)
    app.pump()
    card = [m for m in app.log if m["kind"] == "question"][-1]
    assert card["qid"] == 1 and "照樣送出" in card["text"] and card["quick"] == ["放回去", "照樣送出"]
    # the page displayed question 1 when the line was started: bound to it, sent once
    assert app.send("放回去", 1, 1)
    wait_idle(app)
    run_until(w, lambda w: w.ex.state == "done")
    app.pump()
    assert any(t.startswith("[系統] 完成") for t in texts(app, "system"))
    assert [m for m in app.log if m["kind"] == "question"][-1]["text"] is None      # card cleared
    assert [m["text"] for m in app.log if m["kind"] == "user"] == ["我要三顆紅色", "總共一紅兩藍", "放回去"]
    assert w.ex.ledger.snapshot()["delivered"] == {"red": 1, "blue": 2}
    assert [m["seq"] for m in app.log] == list(range(len(app.log)))
    # the conversation log: the words, the model's intent and sent command, and the page's lines, with the clock
    kept = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert all(r["wall"] for r in kept)
    assert [r["text"] for r in kept if r["kind"] == "user"] == ["我要三顆紅色", "總共一紅兩藍", "放回去"]
    turns = [r["record"] for r in kept if r["kind"] == "turn"]
    assert [t["user"] for t in turns] == ["我要三顆紅色", "總共一紅兩藍", "放回去"]
    assert turns[-1]["attempts"][-1]["sent"]["cmd"] == "task_answer"
    assert any(l["text"].startswith("[系統] 完成") for r in kept if r["kind"] == "lines" for l in r["lines"])


def test_answer_to_a_question_the_page_never_showed_is_not_sent():
    w, app = make(["red", "red", "red", "blue", "blue", "yellow"],
                  [I("order_total", [("red", 3)]), I("order_total", [("red", 1), ("blue", 2)]),
                   I("answer", question_id=1, choice="return")])
    app.send("三紅", None, None)
    wait_idle(app)
    run_until(w, lambda w: w.ex.skill is not None and w.ex.skill.name == "place" and w.ex.skill.params["nth"] == 2
              and w.ex.skill.phase == "transport")
    app.send("一紅兩藍", None, None)
    wait_idle(app)
    run_until(w, lambda w: w.ex.question is not None)
    # no pump: the page has not drawn question 1, so the line carries shown=None
    app.send("放回去", None, None)
    wait_idle(app)
    sent = [a["sent"]["cmd"] for r in app.agent.transcript if "attempts" in r for a in r["attempts"] if "sent" in a]
    assert sent == ["task_order", "task_order"]
    assert any("問題 1" in t for t in texts(app))     # the full open question is shown instead


def test_one_turn_at_a_time():
    w, app = make(["red"], [I("status")])
    gate = threading.Event()
    real = app.agent.handle
    app.agent.handle = lambda text, shown=None: (gate.wait(5), real(text, shown=shown))[1]
    assert app.send("現在做到哪？", None, None)
    assert not app.send("再一次", None, None)
    gate.set()
    wait_idle(app)
    assert app.send("   ", None, None) and [m["text"] for m in app.log if m["kind"] == "user"] == ["現在做到哪？"]


def test_http_page_send_and_events():
    w, app = make(["red", "blue"], [I("order_total", [("red", 1)])])
    app.put("ready")
    ref = {"app": app, "boot": []}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler(ref, Stt(None, "cpu")))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "SO-101 任務助理" in page and "/api/events" in page
        assert json.loads(urllib.request.urlopen(base + "/api/info").read()) == {"stt": False, "stt_error": None, "wrist": False}
        req = urllib.request.Request(base + "/api/send", data=json.dumps({"text": "一顆紅色"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        assert json.loads(urllib.request.urlopen(req).read()) == {"ok": True}
        wait_idle(app)
        stt = urllib.request.Request(base + "/api/stt", data=b"x", method="POST")
        try:
            urllib.request.urlopen(stt)
            raise AssertionError("stt without a model must answer 501")
        except urllib.error.HTTPError as e:
            assert e.code == 501
        r = urllib.request.urlopen(base + "/api/events", timeout=5)
        got = []
        while len(got) < len(app.log):
            line = r.readline().decode()
            if line.startswith("data: "):
                got.append(json.loads(line[6:]))
        r.close()
        assert [m["kind"] for m in got][:2] == ["ready", "user"]
        assert any(m["kind"] == "lines" and m["lines"][0]["text"] == "好的，要 紅色 1。" for m in got)
    finally:
        srv.shutdown()


def test_block_map_follows_the_task_state():
    w, app = make(["red", "red", "blue"], [])
    w.step()
    app.pump()
    m = [x for x in app.log if x["kind"] == "scene"][-1]["scene"]
    assert sorted(b["block"] for b in m["blocks"]) == [0, 1, 2] and all(b["reachable"] for b in m["blocks"])
    assert m["names"] == {"red": "紅色", "blue": "藍色"} and m["frame"]["up"] == [1.0, 0.0]
    n = len(app.log)
    app.pump()
    assert len(app.log) == n          # unchanged: not sent again


def test_tool_list_on_the_real_server_runs_without_the_model_and_park_waits_for_the_motion():
    """11/30: the page's 「/」 tools on tools/real_task_server.py (fake table): status and look without the model, the
    real-only tools only for --backend real, and /park ends the server only after the motion under way is done."""
    import socket
    from real_task_server import moving, serve
    from agentic_sim.real_task.arm import FakeArm
    from agentic_sim.real_task.session import RealHandler, RealSession
    from agentic_sim.server.client import SimClient
    from test_real_task import FINALS

    assert {t["name"] for t in WebChat(lambda name: None, ReplayLLM([]), CFG).tools} >= {"status", "order", "help"}
    assert not {"look", "continue", "park"} & {t["name"] for t in WebChat(lambda name: None, ReplayLLM([]), CFG).tools}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    arm = FakeArm(FINALS, seconds=0.4)
    session = RealSession(arm, log=lambda *a: None)
    server = threading.Thread(target=serve, args=(session, RealHandler(session, fake=True), port, lambda *a: None),
                              daemon=True)
    server.start()
    time.sleep(0.2)
    clients = {}

    def call(name):
        if name not in clients:
            clients[name] = SimClient("127.0.0.1", port, name=name)
            clients[name].connect()
        return clients[name].call

    app = WebChat(call, ReplayLLM([]), CFG, backend="real")
    assert {"look", "continue", "park"} <= {t["name"] for t in app.tools}
    assert app.run_tool("look") == ["D455 剛看到：粉盤 藍色 2、紅色 1、黃色 1，米盤 無。"]
    assert app.run_tool("status")[0].startswith("目前沒有任務")
    assert app.run_tool("continue") == ["手臂沒有在待命，不用繼續。"]
    call("chat-web")("task_order", counts={"yellow": 1}, mode="total")
    end = time.monotonic() + 5
    while call("diag")("task_state").get("state") != "done" and time.monotonic() < end:
        time.sleep(0.02)
    arm.add("purple", (0.25, 0.20))                         # the operator puts one more block down
    assert "紫色 1" in app.run_tool("look")[0]           # waits for the executor's look, then says what it saw
    end = time.monotonic() + 5
    while "purple" not in call("diag")("task_state")["storage"] and time.monotonic() < end:
        time.sleep(0.02)
    assert call("diag")("task_state")["storage"].get("purple") == 1
    app.agent.history = [{"role": "user", "content": "x"}]
    reply = app.run_tool("reset")[0]
    assert "重新開始" in reply and "紫色 1" in reply and app.agent.history == [] and app.reporter.events_seen == 0
    assert call("diag")("task_state")["active"] is False
    from chat_web import route
    assert route("要重下單，你看一下桌面", app.tools) == "reset" and route("看一下桌面", app.tools) == "look"
    assert route("我要最左邊那顆藍色", app.tools) is None and route("米盤上有什麼？", app.tools) == "look"
    call("chat-web")("task_order", counts={"red": 1}, mode="total")
    end = time.monotonic() + 5
    while not moving(session) and time.monotonic() < end:
        time.sleep(0.01)
    assert moving(session)
    assert app.tool("park") == {"ok": True}
    wait_idle(app)
    assert "伺服器收到結束" in texts(app)[-1]
    time.sleep(0.1)
    assert server.is_alive()                 # the pick under way is not cut off
    server.join(5)
    assert not server.is_alive() and not moving(session)
    assert app.tool("nope")["ok"] is False


def test_server_console_q_ends_and_ctrl_c_while_idle_only_says_how():
    import socket
    from real_task_server import ServerTerminal, serve
    from agentic_sim.real_task.arm import FakeArm
    from agentic_sim.real_task.session import RealHandler, RealSession
    from test_real_task import FINALS

    class Raw:
        def __init__(self):
            self.keys, self.asked = ["esc", "q", "q"], []

        def key(self, wait=0.0):
            return self.keys.pop(0) if self.keys else None

        def choose(self, prompt, options):
            self.asked.append(prompt)
            return "y"

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    raw, said = Raw(), []
    session = RealSession(FakeArm(FINALS, seconds=0.01), log=lambda *a: None)
    t = threading.Thread(target=serve, args=(session, RealHandler(session, fake=True), port, said.append,
                                            ServerTerminal(raw)), daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()
    assert any("只在動作中暫停" in x for x in said) and any("再按一次 q" in x for x in said)
    assert not raw.asked                       # no blocking prompt: the server kept serving while it waited



def test_new_order_phrases_clear_the_ledger_like_the_reset_tool():
    """12/02: 「重新訂訂單」 only got 「請告訴我新的需求」, and the next 「藍2」 was added to the old order."""
    from chat_web import TOOLS, route
    tools = [{"name": t["name"]} for t in TOOLS]
    for said in ("重新訂訂單", "重新下單", "新訂單", "清空訂單", "重新開始"):
        assert route(said, tools) == "reset", said
    assert route("再訂兩顆藍色", tools) is None
