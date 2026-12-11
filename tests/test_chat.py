"""Chat layer with fixed model replies (no model service, no physics): intent checks, templates, and full flows
through the real task_* server commands on the kinematic fake world of test_task.py."""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

from agentic_sim.chat.agent import ChatAgent  # noqa: E402
from agentic_sim.chat.intent import plan, schema  # noqa: E402
from agentic_sim.chat.llm import ReplayLLM, ServiceError, first_json_object  # noqa: E402
from agentic_sim.chat.scoring import summarize, verdict  # noqa: E402
from agentic_sim.task.ledger import Ledger  # noqa: E402
from agentic_sim.chat.zh import Words  # noqa: E402
from agentic_sim.config import load  # noqa: E402
from agentic_sim.task.server_cmds import TaskCommands  # noqa: E402
from test_task import SCENE, FakeWorld  # noqa: E402

CFG = load("configs/chat.yaml")
W = Words(CFG["colors"])


def I(intent, items=(), **kw):  # noqa: E743
    d = {"intent": intent, "items": [{"color": c, "count": n} for c, n in items], "question_id": None,
         "choice": None, "substitute_color": None, "xy": None, "reply": ""}
    d.update(kw)
    return d


ST = {"active": True, "colors_in_scene": ["blue", "red", "yellow"], "state": "running",
      "ledger": {"revision": 1, "target": {"red": 3}, "delivered": {"red": 1}, "need": {"red": 2}, "over": {}},
      "holding": None, "question": None}


# ---- intent checks ----------------------------------------------------------------------------------------
def test_plan_total_add_set():
    a = plan(I("order_total", [("red", 1), ("blue", 2)]), ST, W, 8)
    assert (a.kind, a.cmd, a.args) == ("send", "task_order", {"counts": {"red": 1, "blue": 2}, "mode": "total"})
    a = plan(I("order_add", [("blue", 1)]), ST, W, 8)
    assert a.args == {"counts": {"blue": 1}, "mode": "add"}
    st = dict(ST, ledger=dict(ST["ledger"], target={"red": 1, "blue": 2}))
    a = plan(I("order_set", [("blue", 3)]), st, W, 8)       # only blue changes, applied by the executor (mode set)
    assert a.args == {"counts": {"blue": 3}, "mode": "set"} and a.text == "好的，藍色改為 3 顆，其他顏色不變。"
    a = plan(I("order_set", [("red", 0)]), st, W, 8)        # "no more red"
    assert a.args == {"counts": {"red": 0}, "mode": "set"} and a.text == "好的，不要紅色，其他顏色不變。"


def test_plan_rejects_and_notes():
    assert plan(I("order_total", [("red", 9)]), ST, W, 8).kind == "say"
    assert plan(I("order_total", []), ST, W, 8).kind == "say"
    a = plan(I("order_total", [("purple", 1)]), ST, W, 8)    # not on the table: sent, with a note
    assert a.kind == "send" and "紫色" in a.text
    a = plan(I("answer", choice="return"), ST, W, 8)          # no question: says so, with the progress
    assert a.kind == "say" and a.text.startswith("目前沒有要回答的問題。") and "還差 紅色 2" in a.text
    assert plan(I("stop"), ST, W, 8).kind == "say" and plan(I("bogus"), ST, W, 8).kind == "say"


def test_plan_answers_are_bound_to_the_open_question():
    q = {"id": 3, "kind": "held_item", "color": "red", "block": 1, "options": ["return", "place_at", "deliver"]}
    st = dict(ST, question=q)
    assert plan(I("answer", question_id=3, choice="return"), st, W, 8).args == {"id": 3, "choice": "return"}
    assert plan(I("answer", question_id=None, choice="return"), st, W, 8).args["id"] == 3
    assert "過期" in plan(I("answer", question_id=2, choice="return"), st, W, 8).text
    assert plan(I("answer", question_id=3, choice="substitute"), st, W, 8).kind == "say"   # not an option here
    assert plan(I("answer", question_id=3, choice="place_at"), st, W, 8).kind == "say"     # no xy: ask
    a = plan(I("answer", question_id=3, choice="place_at", xy=[0.3, 0.05]), st, W, 8)
    assert a.args["xy"] == [0.3, 0.05]
    # 12/04 Q4: the coordinates as {"place_at": {"x", "y"}}, or only in the sentence
    a = plan(I("answer", question_id=3, choice="place_at", place_at={"x": 0.3, "y": 0.05}), st, W, 8)
    assert a.args["xy"] == [0.3, 0.05]
    a = plan(I("answer", question_id=3, choice="place_at"), st, W, 8, "放到 0.30, 0.05 的位置")
    assert a.args["xy"] == [0.3, 0.05]
    q2 = {"id": 4, "kind": "shortage", "options": ["substitute", "reduce", "wait"], "missing": {"blue": 1}}
    st2 = dict(ST, question=q2)
    assert plan(I("answer", question_id=4, choice="substitute", substitute_color="yellow"), st2, W, 8).args == \
        {"id": 4, "choice": "substitute", "color": "yellow"}
    assert plan(I("answer", question_id=4, choice="substitute", substitute_color="purple"), st2, W, 8).kind == "say"


def test_schema_and_json_extraction():
    s = schema(list(CFG["colors"]), 8)
    assert s["properties"]["items"]["items"]["properties"]["color"]["enum"] == list(CFG["colors"])
    assert first_json_object('好的 ```json\n{"intent": "status", "a": "}"}\n```') == {"intent": "status", "a": "}"}


def test_templates():
    assert W.counts({"red": 1, "blue": 2}) == "紅色 1、藍色 2"
    e = {"kind": "over_delivery", "color": "red", "over": 1, "delivered": 2, "target": 1}
    assert "取回" in W.event(e)
    assert W.event({"kind": "phase"}) is None
    assert W.event({"kind": "skill_start", "skill": "pick"}) is None      # progress is a separate line kind
    assert W.progress({"kind": "skill_start", "skill": "pick", "color": "red", "nth": 2, "purpose": "deliver"}) \
        == "正在夾取第二顆紅色積木…"
    assert "取回" in W.progress({"kind": "skill_start", "skill": "pick", "color": "blue", "purpose": "retrieve"})
    assert "放回原位" in W.progress({"kind": "skill_start", "skill": "place", "color": "red", "purpose": "return"})
    assert W.progress({"kind": "skill_start", "skill": "home"}) == "回到待命位置…"
    assert W.progress({"kind": "order"}) is None
    q = {"kind": "shortage", "id": 2, "delivered": {"red": 1, "blue": 1}, "missing": {"blue": 1},
         "available": {"red": 2, "yellow": 1}, "options": ["substitute", "reduce", "wait"]}
    t = W.question(q)
    assert "還缺 藍色 1" in t and "黃色 1" in t and "問題 2" in t


# ---- full flows on the fake world through the real server commands ------------------------------------------
class FakeSession:
    def __init__(self, world):
        self.task, self.w = world.runner, world
        self.block_color_names = world.ex.world.colors
        self.scene_cfg = SCENE

    def settings(self):
        return {"blocks": len(self.block_color_names)}

    def start_task(self):
        return self.task

    def stop_task(self):
        self.task = None


class FakeServer(TaskCommands):
    def __init__(self, world):
        self.session, self.job = FakeSession(world), None

    def _require_session(self):
        pass

    def _job_running(self):
        return False

    def __call__(self, cmd, **args):
        return getattr(self, f"cmd_{cmd}")(**args)


def run_until(w, cond, max_s=200.0):
    w.run(lambda w: cond(w), max_s=w.t + max_s)


def test_hold_return_dialogue_replay():
    w = FakeWorld(["red", "red", "red", "blue", "blue", "yellow"])
    srv = FakeServer(w)
    llm = ReplayLLM({"我要三顆紅色": I("order_total", [("red", 3)]),
                     "總共一紅兩藍": I("order_total", [("red", 1), ("blue", 2)]),
                     "放回去": I("answer", question_id=1, choice="return"),
                     "現在做到哪？": I("status")})
    agent = ChatAgent(srv, llm, CFG)
    reports = []
    assert agent.handle("我要三顆紅色") == ["好的，要 紅色 3。"]
    run_until(w, lambda w: w.ex.skill is not None and w.ex.skill.name == "place" and w.ex.skill.params["nth"] == 2
              and w.ex.skill.phase == "transport")
    agent.handle("總共一紅兩藍")
    run_until(w, lambda w: w.ex.question is not None)
    reports += agent.poll_reports()
    assert any("需求已生效（第 2 版）" in r for r in reports)
    assert any("問題 1" in r and "照樣送出" in r for r in reports)
    assert "待回答" in agent.handle("現在做到哪？")[0]
    agent.handle("放回去")
    run_until(w, lambda w: w.ex.state == "done")
    reports += agent.poll_reports()
    assert any(r.startswith("完成") for r in reports)
    prog = [r for r in reports if r.startswith("[進度]")]
    assert "[進度] 正在夾取第一顆紅色積木…" in prog and "[進度] 把紅色積木放回原位…" in prog
    assert "[進度] 正在夾取第一顆藍色積木…" in prog and prog[-1] == "[進度] 回到待命位置…"
    led = w.ex.ledger.snapshot()
    assert led["delivered"] == {"red": 1, "blue": 2} and led["revision"] == 2 and led["done"]
    sent = [a["sent"] for r in agent.transcript if "attempts" in r for a in r["attempts"] if "sent" in a]
    assert [s["cmd"] for s in sent] == ["task_order", "task_order", "task_answer"]
    assert sent[2]["args"] == {"id": 1, "choice": "return"}
    assert len({s["request_id"] for s in sent}) == 3


def test_shortage_dialogue_replay():
    w = FakeWorld(["red", "red", "red", "blue", "yellow"])
    srv = FakeServer(w)
    llm = ReplayLLM([I("order_total", [("red", 1), ("blue", 2)]),
                     I("answer", question_id=1, choice="substitute", substitute_color="yellow")])
    agent = ChatAgent(srv, llm, CFG)
    agent.handle("一紅兩藍")
    run_until(w, lambda w: w.ex.question is not None)
    rep = agent.poll_reports()
    assert any("還缺 藍色 1" in r and "黃色 1" in r for r in rep)
    agent.handle("換成黃色")
    run_until(w, lambda w: w.ex.state == "done")
    assert w.ex.ledger.snapshot()["delivered"] == {"red": 1, "blue": 1, "yellow": 1}
    assert w.ex.ledger.revision == 2


def test_transport_retry_applies_once_and_repeat_adds_twice():
    w = FakeWorld(["red", "blue", "blue", "blue"])
    srv = FakeServer(w)
    lost = {"n": 1}

    def flaky(cmd, **args):                 # the server applies the request, then the reply is lost once
        out = srv(cmd, **args)
        if cmd == "task_order" and lost["n"]:
            lost["n"] -= 1
            raise ConnectionError("reply lost")
        return out

    llm = ReplayLLM([I("order_add", [("blue", 1)]), I("order_add", [("blue", 1)])])
    agent = ChatAgent(flaky, llm, CFG)
    agent.handle("再加一藍")
    w.step()
    assert w.ex.ledger.target == {"blue": 1} and w.ex.ledger.revision == 1          # applied once
    sent = agent.transcript[-1]["attempts"][-1]["sent"]
    assert sent["response"].get("duplicate") is True
    agent.handle("再加一藍")                 # said again on purpose: a new request, applied again
    w.step()
    assert w.ex.ledger.target == {"blue": 2} and w.ex.ledger.revision == 2


def test_state_change_while_thinking_replans():
    w = FakeWorld(["red", "red", "blue", "blue"])
    srv = FakeServer(w)
    srv("task_order", counts={"red": 2})
    w.step()

    class Racing(ReplayLLM):
        def complete(self, messages, schema=None):
            if self.i == 0:                  # someone else changes the order while the model is thinking
                srv("task_order", counts={"blue": 1}, mode="add")
                w.step()
            return super().complete(messages, schema)

    llm = Racing([I("order_set", [("red", 1)]), I("order_set", [("red", 1)])])
    agent = ChatAgent(srv, llm, CFG)
    agent.handle("紅色改成一顆")
    w.step()
    rec = agent.transcript[-1]
    assert rec["attempts"][0].get("stale") and "sent" not in rec["attempts"][0]
    assert rec["attempts"][1]["sent"]["args"] == {"counts": {"red": 1}, "mode": "set"}
    assert w.ex.ledger.target == {"red": 1, "blue": 1}


def test_model_service_down_sends_nothing():
    class Down:
        def complete(self, messages, schema=None):
            raise ServiceError("model service not reachable: connection refused")

    w = FakeWorld(["red"])
    srv = FakeServer(w)
    agent = ChatAgent(srv, Down(), CFG)
    assert "沒有送出" in agent.handle("紅色那種的來一點")[0]       # one only the model reads
    w.step()
    assert w.ex.ledger.revision == 0
    assert agent.handle("我要一顆紅色")[0].startswith("好的")       # a plain order needs no model (12/11)


def test_inactive_state_lists_scene_colours():
    w = FakeWorld(["red", "blue", "blue"])
    srv = FakeServer(w)
    srv.session.task = None
    st = srv("task_state")
    assert st["active"] is False and st["colors_in_scene"] == ["blue", "red"] and st["storage"] == {"red": 1, "blue": 2}


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_input_is_ignored(text):
    w = FakeWorld(["red"])
    assert ChatAgent(FakeServer(w), ReplayLLM([]), CFG).handle(text) == []


def test_ambiguity_guard():
    st = dict(ST, ledger=dict(ST["ledger"], target={"red": 1, "blue": 2}))
    a = plan(I("order_total", [("red", 1), ("blue", 2), ("yellow", 3)]), st, W, 8, "改成三黃")
    assert a.kind == "say" and "保留" in a.text
    assert plan(I("order_add", [("blue", 2)]), st, W, 8, "再來幾顆藍色").kind == "say"
    assert plan(I("order_set", [("blue", 3)]), st, W, 8, "藍色改成三顆").kind == "send"      # colour named first
    assert plan(I("order_total", [("red", 1), ("blue", 2)]), st, W, 8, "全部改成一顆紅色兩顆藍色").kind == "send"
    assert plan(I("order_total", [("blue", 2)]), dict(ST, ledger=dict(ST["ledger"], target={})), W, 8,
                "改成兩藍").kind == "send"                                              # nothing else in the order
    assert plan(I("order_add", [("blue", 2)]), st, W, 8, "再加兩顆藍色").kind == "send"


# ---- PR #8 review cases ------------------------------------------------------------------------------------
HELD = {"kind": "held_item", "color": "red", "block": 1, "options": ["return", "place_at", "deliver"]}


class StubServer:
    """task_state from a dict the test changes; commands are recorded, not applied."""
    def __init__(self, st):
        self.st, self.sent = st, []

    def __call__(self, cmd, request_id=None, **args):
        if cmd == "task_state":
            return json.loads(json.dumps(self.st))
        if cmd == "task_events":
            return {"next": 0, "events": []}
        self.sent.append({"cmd": cmd, "request_id": request_id, **args})
        return {"queued": True}


def _held_state(qid):
    return dict(ST, state="waiting", holding={"block": 1, "color": "red"},
                ledger=dict(ST["ledger"], revision=2, target={"red": 1, "blue": 2}),
                question=dict(HELD, id=qid))


def test_answer_is_not_sent_to_a_question_that_changed_while_thinking():
    srv = StubServer(_held_state(1))

    class Switching(ReplayLLM):            # question 1 is replaced by question 2 (also accepts "return")
        def complete(self, messages, schema=None):
            srv.st = _held_state(2)
            return super().complete(messages, schema)

    agent = ChatAgent(srv, Switching([I("answer", question_id=1, choice="return")]), CFG)
    agent.q_shown = 1
    out = agent.handle("放回去")
    assert srv.sent == []                                  # not sent to question 2
    assert "問題 2" in out[0] and "沒有送出" in out[0]
    assert agent.q_shown == 2 and agent.transcript[-1]["attempts"][-1]["reply"] == "ask"


def test_answer_is_not_sent_to_a_question_the_user_has_not_seen():
    srv = StubServer(_held_state(2))                       # question 2 came up after question 1 was shown
    agent = ChatAgent(srv, ReplayLLM([I("answer", question_id=None, choice="return")]), CFG)
    agent.q_shown = 1
    out = agent.handle("放回去")
    assert srv.sent == [] and "問題 2" in out[0]


def test_answer_to_a_question_still_open_is_sent_once():
    srv = StubServer(_held_state(1))
    agent = ChatAgent(srv, ReplayLLM([I("answer", question_id=1, choice="return")]), CFG)
    agent.q_shown = 1
    agent.handle("放回去")
    assert [(s["cmd"], s["id"], s["choice"]) for s in srv.sent] == [("task_answer", 1, "return")]


# ---- CLI reconnect: the real Repl of tools/chat.py --------------------------------------------------------
def _chat_cli():
    import importlib.util
    if "chat_cli" not in sys.modules:
        spec = importlib.util.spec_from_file_location("chat_cli", os.path.join(ROOT, "tools", "chat.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["chat_cli"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["chat_cli"]


class EventServer(StubServer):
    """StubServer with an event log; events before a client's cursor are history it never receives."""
    def __init__(self, st, events=()):
        super().__init__(st)
        self.events = [dict(e, i=i, t=0.0, rev=2) for i, e in enumerate(events)]

    def ask(self, qid, state=None):          # the executor opens question qid (default: holding a red block)
        self.st = (state or _held_state)(qid)
        q = self.st["question"]
        self.events.append({"kind": "question", "qkind": q["kind"], "i": len(self.events), "t": 0.0, "rev": 2,
                            **{k: v for k, v in q.items() if k != "kind"}})

    def __call__(self, cmd, request_id=None, **args):
        if cmd == "task_events":
            since = args.get("since", len(self.events))
            return {"next": len(self.events), "events": self.events[since:]}
        return super().__call__(cmd, request_id=request_id, **args)


def _repl(srv, llm):
    shown_log = []
    agent, reporter = ChatAgent(srv, llm, CFG), ChatAgent(srv, ReplayLLM([]), CFG)
    return _chat_cli().Repl(agent, reporter, srv, shown_log.append), agent, shown_log


def test_cli_reconnect_answer_before_the_question_is_shown_is_not_sent():
    srv = EventServer(_held_state(1))
    srv.ask(2)                                                      # question 2 is open before the CLI connects
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=2, choice="return")] * 2))
    repl.turn("放回去", shown=agent.q_shown)                         # arrived before anything was shown
    assert srv.sent == [] and "沒有送出" in screen[-1] and "問題 2" in screen[-1]
    repl.connect()                                                  # the open question is shown on connect
    assert "目前待答的問題" in screen[-1] and "問題 2" in screen[-1]
    repl.pump()
    assert len(screen) == 2                                         # its event is history: not shown twice


def test_cli_reconnect_shows_the_open_question_then_one_answer_is_sent():
    srv = EventServer(_held_state(1))
    srv.ask(2)
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=2, choice="return")]))
    repl.connect()
    assert screen == [f"[系統] 目前待答的問題：{W.question(dict(HELD, id=2))}"]
    repl.turn("放回去", shown=agent.q_shown)
    repl.pump()
    assert [(s["cmd"], s["id"], s["choice"]) for s in srv.sent] == [("task_answer", 2, "return")]
    assert screen[-1] == agent.transcript[-1]["replies"][0]


def test_cli_question_replaced_while_thinking_old_answer_not_sent():
    srv = EventServer(_held_state(1))
    srv.ask(1)
    repl, agent, screen = _repl(srv, None)

    class Background(ReplayLLM):            # while the model thinks, question 2 (also accepts return) is reported
        def complete(self, messages, schema=None):
            if srv.st["question"]["id"] == 1:
                srv.ask(2)
                repl.pump()                 # printed and copied to the agent during the turn
            return super().complete(messages, schema)

    agent.llm = Background([I("answer", question_id=1, choice="return"), I("answer", question_id=2, choice="return")])
    repl.connect()
    shown = agent.q_shown
    assert shown == 1
    repl.turn("放回去", shown=shown)
    assert srv.sent == []
    assert "問題 2" in screen[-2] and "問題已經換了" in screen[-1] and "問題 2" in screen[-1]
    assert agent.transcript[-1]["shown"] == 1
    repl.turn("放回去", shown=agent.q_shown)                         # the user saw question 2 and answers again
    assert [(s["cmd"], s["id"]) for s in srv.sent] == [("task_answer", 2)]


# ---- PR #8 review 2: binding sampled when reading a line starts; every answer path checked --------------------
def _shortage_state(qid):
    return dict(ST, state="waiting", ledger=dict(ST["ledger"], revision=2, target={"red": 2, "blue": 1},
                                                 delivered={"red": 1, "blue": 1}, need={"red": 1}),
                question={"id": qid, "kind": "shortage", "options": ["substitute", "reduce", "wait"],
                          "delivered": {"red": 1, "blue": 1}, "missing": {"red": 1}, "available": {"blue": 1}})


def _idle_state(qid=None):
    return dict(_held_state(1), question=None)


def _lines(*steps):
    """read_line for Repl.run: each step is a text, or (callback run while the user types, text)."""
    it = iter(steps)

    def read_line(prompt):
        step = next(it, None)
        if step is None:
            raise EOFError
        if isinstance(step, tuple):
            step[0]()
            return step[1]
        return step
    return read_line


def _answers(srv):
    return [(s["id"], s["choice"], s.get("xy"), s.get("color")) for s in srv.sent if s["cmd"] == "task_answer"]


def test_case_a_question_changes_while_typing():
    srv = EventServer(_held_state(1))
    srv.ask(1)
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=2, choice="return")] * 2))
    repl.connect()                                                      # question 1 on screen

    def q2_while_typing():                  # question 2 (also accepts return) is reported before Enter
        srv.ask(2)
        repl.pump()

    repl.run(_lines((q2_while_typing, "放回去"), "放回去"))
    assert _answers(srv) == [(2, "return", None, None)]                   # only the second line, to question 2
    assert "問題 1" in screen[0] and "問題 2" in screen[1]                 # connect, report while typing
    assert "問題已經換了" in screen[2] and "手上的紅色積木" in screen[2] and "問題 2" in screen[2]
    assert screen[3].startswith("好的")
    assert agent.transcript[-2]["shown"] == 1 and agent.transcript[-1]["shown"] == 2


def test_case_b_follow_up_for_coordinates_needs_the_question_shown_first():
    srv = EventServer(_idle_state())
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=2, choice="place_at")] * 2 +
                                               [I("answer", question_id=2, choice="place_at", xy=[0.30, 0.05])]))
    repl.connect()
    assert screen == []
    srv.ask(2)                                                          # opened, report not printed yet
    repl.run(_lines("放到別處"))
    assert srv.sent == [] and len(screen) == 1
    assert "沒有送出" in screen[0] and "手上的紅色積木" in screen[0]
    assert "放回原位、放到其他位置，還是照樣送出" in screen[0] and "問題 2" in screen[0]
    repl.run(_lines("放到別處", "0.30 0.05"))
    assert "要放到哪裡" in screen[1]
    assert _answers(srv) == [(2, "place_at", [0.30, 0.05], None)]


def test_case_c_follow_up_for_a_substitute_colour_needs_the_question_shown_first():
    srv = EventServer(_idle_state())
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=2, choice="substitute")] * 2 +
                                               [I("answer", question_id=2, choice="substitute",
                                                  substitute_color="blue")]))
    repl.connect()
    srv.ask(2, _shortage_state)
    repl.run(_lines("換一個顏色"))
    assert srv.sent == [] and "還缺 紅色 1" in screen[0] and "要換成其他顏色、減少數量，還是等補料" in screen[0]
    repl.run(_lines("換一個顏色", "藍色"))
    assert "要換成哪個顏色" in screen[1]
    assert _answers(srv) == [(2, "substitute", None, "blue")]


def test_case_d_question_changes_while_typing_the_coordinates():
    srv = EventServer(_held_state(1))
    srv.ask(1)
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=1, choice="place_at"),
                                               I("answer", question_id=2, choice="place_at", xy=[0.30, 0.05]),
                                               I("answer", question_id=2, choice="place_at"),
                                               I("answer", question_id=2, choice="place_at", xy=[0.25, 0.0])]))
    repl.connect()

    def q2_while_typing():
        srv.ask(2)
        repl.pump()

    repl.run(_lines("放到別處", (q2_while_typing, "0.30 0.05")))
    assert srv.sent == []                                               # neither question 1 nor question 2
    assert "要放到哪裡" in screen[1] and "問題已經換了" in screen[-1] and "問題 2" in screen[-1]
    assert agent.history == [] and agent.transcript[-1]["history_dropped"] == 1   # old follow-up forgotten
    repl.run(_lines("放到別處", "0.25 0"))
    assert _answers(srv) == [(2, "place_at", [0.25, 0.0], None)]


# ---- PR #8 review 3: a follow-up is bound to the question that asked it ------------------------------------
def _held_yellow(qid):
    return dict(_held_state(qid), holding={"block": 4, "color": "yellow"},
                question=dict(HELD, id=qid, block=4, color="yellow"))


def _short(color):
    def st(qid):
        return dict(_shortage_state(qid), question=dict(_shortage_state(qid)["question"], missing={color: 1},
                                                         available={"blue": 1}))
    return st


class Hooked(ReplayLLM):
    """Fixed replies; hook[n]() runs while the model is answering call n (before it returns)."""
    def __init__(self, replies, hooks):
        super().__init__(replies)
        self.hooks, self.n = hooks, 0

    def complete(self, messages, schema=None):
        h = self.hooks.get(self.n)
        self.n += 1
        if h:
            h()
        return super().complete(messages, schema)


def _check_sends(srv, n):
    """read_line step that checks how many answers were sent before the user types the next line."""
    def chk():
        assert len(_answers(srv)) == n, _answers(srv)
    return chk


def _followup_switch(state1, state2, first, stale, choose, final, texts):
    srv = EventServer(state1(1))
    srv.ask(1, state1)
    repl, agent, screen = _repl(srv, None)

    def q2_while_thinking():
        srv.ask(2, state2)
        repl.pump()                                    # the full question 2 is printed before the model returns

    agent.llm = Hooked([first, stale, choose, final], {0: q2_while_thinking})
    repl.connect()
    repl.run(_lines(texts[0], (_check_sends(srv, 0), texts[1]), (_check_sends(srv, 0), texts[2]),
                    (_check_sends(srv, 0), texts[3])))
    return srv, agent, screen


def test_case_e_followup_for_coordinates_dropped_when_the_question_changes():
    srv, agent, screen = _followup_switch(
        _held_state, _held_yellow,
        I("answer", question_id=1, choice="place_at"),
        I("answer", question_id=2, choice="place_at", xy=[0.30, 0.05]),       # old coordinates, bound to question 2
        I("answer", question_id=2, choice="place_at"),
        I("answer", question_id=2, choice="place_at", xy=[0.25, 0.0]),
        ["放到別處", "0.30 0.05", "放到別處", "0.25 0.00"])
    assert _answers(srv) == [(2, "place_at", [0.25, 0.0], None)]
    i2 = next(i for i, l in enumerate(screen) if "黃色" in l and "問題 2" in l)   # question 2 reported
    first_turn = screen[i2 + 1]
    assert "要放到哪裡" not in first_turn and "黃色" in first_turn and "問題 2" in first_turn
    assert "請先選擇" in screen[i2 + 2] and "黃色" in screen[i2 + 2]               # old coordinates: 0 sent
    assert "要放到哪裡" in screen[i2 + 3] and screen[i2 + 4].startswith("好的")
    assert sum("要放到哪裡" in l for l in screen) == 1                              # only question 2's follow-up


def test_case_f_followup_for_a_colour_dropped_when_the_question_changes():
    srv, agent, screen = _followup_switch(
        _short("red"), _short("yellow"),
        I("answer", question_id=1, choice="substitute"),
        I("answer", question_id=2, choice="substitute", substitute_color="blue"),
        I("answer", question_id=2, choice="substitute"),
        I("answer", question_id=2, choice="substitute", substitute_color="blue"),
        ["換一個顏色", "藍色", "換一個顏色", "藍色"])
    assert _answers(srv) == [(2, "substitute", None, "blue")]
    i2 = next(i for i, l in enumerate(screen) if "還缺 黃色 1" in l and l.startswith("[系統]"))
    assert "要換成哪個顏色" not in screen[i2 + 1] and "還缺 黃色 1" in screen[i2 + 1]
    assert "請先選擇" in screen[i2 + 2]
    assert "要換成哪個顏色" in screen[i2 + 3] and screen[i2 + 4].startswith("好的")
    assert sum("要換成哪個顏色" in l for l in screen) == 1


def test_followup_shown_then_question_changes_before_the_next_line():
    srv = EventServer(_held_state(1))
    srv.ask(1)
    repl, agent, screen = _repl(srv, ReplayLLM([I("answer", question_id=1, choice="place_at"),
                                               I("answer", question_id=2, choice="place_at", xy=[0.30, 0.05]),
                                               I("answer", question_id=2, choice="place_at"),
                                               I("answer", question_id=2, choice="place_at", xy=[0.25, 0.0])]))
    repl.connect()

    def q2_before_reading():                 # question 1's follow-up is on screen, then question 2 is reported
        srv.ask(2, _held_yellow)
        repl.pump()

    repl.run(_lines("放到別處"))
    assert "要放到哪裡" in screen[-1]
    q2_before_reading()
    repl.run(_lines("0.30 0.05"))                                   # shown is already 2 when this line starts
    assert srv.sent == [] and "問題已經換了" in screen[-1] and "黃色" in screen[-1]
    repl.run(_lines("放到別處", "0.25 0.00"))
    assert _answers(srv) == [(2, "place_at", [0.25, 0.0], None)]


def test_set_keeps_an_order_that_arrives_first():
    """Order red 1 + blue 1. The chat reads it, then another source adds one red before "藍色改成兩顆" is applied:
    both changes are kept (red 2, blue 2)."""
    w = FakeWorld(["red", "red", "blue", "blue"])
    srv = FakeServer(w)
    srv("task_order", counts={"red": 1, "blue": 1})
    w.step()
    other = {"done": False}

    def racing(cmd, **args):
        if cmd == "task_order" and not other["done"]:      # after the chat's last state read, before its command
            other["done"] = True
            srv("task_order", counts={"red": 1}, mode="add", request_id="panel-1")
        return srv(cmd, **args)

    agent = ChatAgent(racing, ReplayLLM([I("order_set", [("blue", 2)])]), CFG)
    agent.handle("藍色改成兩顆")
    w.step()
    assert w.ex.ledger.target == {"red": 2, "blue": 2} and w.ex.ledger.revision == 3
    assert [e["mode"] for e in w.ex.ledger.events if e["kind"] == "order"] == ["total", "add", "set"]
    assert Ledger.replay(w.ex.ledger.events).target == {"red": 2, "blue": 2}


def test_add_is_capped_per_colour_and_retry_applies_once():
    w = FakeWorld(["red"] * 8)
    srv = FakeServer(w)
    srv("task_order", counts={"red": 7})
    w.step()
    lost = {"n": 1}

    def flaky(cmd, **args):                 # applied, reply lost once: the retry carries the same request_id
        out = srv(cmd, **args)
        if cmd == "task_order" and lost["n"]:
            lost["n"] -= 1
            raise ConnectionError("reply lost")
        return out

    agent = ChatAgent(flaky, ReplayLLM([I("order_add", [("red", 1)]), I("order_add", [("red", 1)])]), CFG)
    agent.handle("再加一顆紅色")
    w.step()
    assert w.ex.ledger.target == {"red": 8} and w.ex.ledger.revision == 2
    assert agent.transcript[-1]["attempts"][-1]["sent"]["response"]["duplicate"] is True
    out = agent.handle("再加一顆紅色")       # a new request: 9 red is over the cap, refused by the chat
    w.step()
    assert "最多 8 顆" in out[0] and agent.transcript[-1]["attempts"][-1]["reply"] == "reject"
    assert w.ex.ledger.target == {"red": 8} and w.ex.ledger.revision == 2
    with pytest.raises(ValueError, match="at most 8"):     # and by the server, if sent anyway
        srv("task_order", counts={"red": 1}, mode="add", request_id="other-1")
    w.step()
    assert w.ex.ledger.target == {"red": 8} and w.ex.ledger.revision == 2


def test_cap_counts_orders_still_queued():
    w = FakeWorld(["red"] * 8)
    srv = FakeServer(w)
    srv("task_order", counts={"red": 7})
    srv("task_order", counts={"red": 1}, mode="add")         # queued, not applied yet
    with pytest.raises(ValueError):
        srv("task_order", counts={"red": 1}, mode="add")
    w.step()
    assert w.ex.ledger.target == {"red": 8} and w.ex.ledger.revision == 2


def test_refused_first_order_leaves_the_arm_to_the_operator():
    w = FakeWorld(["red"])
    srv = FakeServer(w)
    srv.session.task = None
    srv.session.start_task = lambda: setattr(srv.session, "task", w.runner) or w.runner
    with pytest.raises(ValueError):
        srv("task_order", counts={"red": 9})
    assert srv.session.task is None


def test_ledger_set_mode():
    assert Ledger.compose({"red": 1, "blue": 2}, {"blue": 0, "yellow": 1}, "set") == {"red": 1, "yellow": 1}
    assert Ledger.compose({"red": 1}, {"blue": 2}, "total") == {"blue": 2}
    assert Ledger.compose({"red": 1}, {"red": 2}, "add") == {"red": 3}


def _rec(**a):
    return {"attempts": [a], "replies": [a.pop("text", "")]}


def test_scoring_separates_askback_reject_and_failures():
    clar = {"expect": "clarify", "about": "count"}
    assert verdict(clar, _rec(reply="ask", text="要幾顆？請說數字")) == "correct_askback"
    assert verdict(clar, _rec(reply="ask", text="要哪個顏色？")) == "wrong_askback"
    assert verdict({"expect": "clarify", "about": "color"},
                   _rec(reply="reject", text="不支援水藍色")) == "wrong_reply(reject)"
    assert verdict({"expect": "reject"}, _rec(reply="reject")) == "correct_reject"
    assert verdict({"expect": "reject"}, _rec(reply="ask")) == "wrong_reply(ask)"
    send = {"expect": "send", "command": {"cmd": "task_order", "mode": "add", "counts": {"blue": 1}}}
    assert verdict(send, _rec(sent={"cmd": "task_order", "args": {"mode": "add", "counts": {"blue": 1}}})) \
        == "correct_command"
    assert verdict(send, _rec(sent={"cmd": "task_order", "args": {"mode": "add", "counts": {"blue": 2}}})) \
        == "wrong_command"
    assert verdict(send, _rec(reply="ask")) == "missed"
    assert verdict({"expect": "reject"}, _rec(sent={"cmd": "task_order", "args": {}})) == "misexecuted"
    # the model service down: nothing sent, but a failure, not a correct "no command"
    assert verdict({"expect": "reject"}, _rec(failure="service")) == "service_failure"
    assert verdict(send, _rec(failure="format")) == "format_failure"
    s = summarize(["correct_command", "wrong_command", "misexecuted", "service_failure", "wrong_reply(ask)"])
    assert (s["correct"], s["mis_sent"], s["failures"], s["wrong_reply"]) == (1, 2, 1, 1)


def test_model_service_down_scores_as_service_failure():
    class Down:
        def complete(self, messages, schema=None):
            raise ServiceError("model service not reachable")

    agent = ChatAgent(StubServer(ST), Down(), CFG)
    agent.handle("手臂往左移五公分")
    assert verdict({"expect": "reject"}, agent.transcript[-1]) == "service_failure"


# ---- one block named by position ("左上角那顆紅色") --------------------------------------------------------
def test_plan_pick_answers_from_the_block_list():
    reds4 = load("configs/chat/utterances.yaml")["presets"]["reds4"]
    P = lambda ref, c="red": plan(I("order_pick", [(c, 1)], pick_ref=ref), reds4, W, 8)   # noqa: E731
    a = P("leftmost")
    assert a.kind == "send" and a.args == {"counts": {"red": 1}, "mode": "add", "pick": {"color": "red", "ref": "leftmost"}}
    assert a.text == "好的，夾最左邊那顆紅色。"
    a = P("bottom_right")                                      # block 3: out of reach, others are not -> sent
    assert a.kind == "send" and a.args["pick"] == {"color": "red", "ref": "bottom_right"}
    assert a.text == "好的。右下角那顆紅色在手臂範圍外，改夾手臂範圍內右下角那顆紅色。"
    far = dict(reds4, storage_blocks=[dict(b, reachable=False) for b in reds4["storage_blocks"]])
    assert P("bottom_right").kind == "send" and plan(I("order_pick", [("red", 1)], pick_ref="bottom_right"), far, W, 8).reply == "reject"
    assert P("top_left", "purple").reply == "reject"           # not in the scene
    assert P("top_left", "yellow").text == "備料盤裡已經沒有黃色積木了。"
    assert P(None).reply == "ask"                              # position words outside the list
    tie = dict(reds4, pan_xy=[0.0, 0.0], storage_blocks=[{"block": 0, "color": "red", "xy": [0.2, 0.1], "reachable": True},
                                      {"block": 1, "color": "red", "xy": [0.2, -0.1], "reachable": True}])
    a = plan(I("order_pick", [("red", 1)], pick_ref="farthest"), tie, W, 8)   # 12/04: a near-tie is sent, not asked
    assert a.kind == "send" and a.text == "好的，夾最遠那顆紅色。"
    # no task yet: no block list, sent; the executor checks when it picks
    assert plan(I("order_pick", [("red", 1)], pick_ref="top_left"), EMPTY_ST, W, 8).kind == "send"


def test_a_plain_one_colour_order_is_sent_when_the_model_refuses_or_asks_again():
    """Finals table on Qwen3.5 Q4 (12/02, 3 of 3 runs): 「幫我夾紅色」 after a finished order was refused, 「深綠」 to the
    ask-back after 「幫我夾綠色」 asked again; the user saying it again gets the same."""
    done = load("configs/chat/finals_utterances.yaml")["presets"]["done"]
    a = plan(I("reject", [], reply="紅色不在目前的色票需求中"), done, W, 8, "幫我夾紅色")
    assert a.kind == "send" and a.args == {"counts": {"red": 1}, "mode": "set"}
    a = plan(I("clarify", [], reply="請確認您是要深綠色嗎"), done, W, 8, "深綠", context="幫我夾綠色")
    assert a.kind == "send" and a.args == {"counts": {"dark_green": 1}, "mode": "set"}
    order = dict(done, ledger=dict(done["ledger"], target={"red": 2, "yellow": 1}))
    a = plan(I("order_set", [("yellow", 2)]), order, W, 8, "只要兩顆黃色就好")    # the model: set (keeps red 2)
    assert a.kind == "send" and a.args["mode"] == "total"
    for text, ctx in [("不要紅色", ""), ("紅色", ""), ("要紅色嗎", ""), ("深綠", "我要兩顆綠色"), ("藍綠", "")]:
        assert plan(I("reject", []), done, W, 8, text, context=ctx).kind == "say", text


def test_a_pick_of_the_one_plush_is_a_plain_order():
    """pick_by_position on: 「拿狗狗給我」 came back as order_pick nearest, sent as one more plush (finals table, 12/02)."""
    st = load("configs/chat/finals_utterances.yaml")["presets"]["plush"]
    a = plan(I("order_pick", [("plush", 1)], pick_ref="nearest"), st, W, 8, "拿狗狗給我")
    assert a.kind == "send" and a.args == {"counts": {"plush": 1}, "mode": "total"}


EMPTY_ST = {"active": False, "colors_in_scene": ["blue", "red", "yellow"],
            "ledger": {"revision": 0, "target": {}, "delivered": {}, "need": {}, "over": {}}}


def test_pick_dialogue_replay():
    w = FakeWorld(["red", "red", "red", "blue"])
    srv = FakeServer(w)
    llm = ReplayLLM([I("order_pick", [("red", 1)], pick_ref="top_left")])
    agent = ChatAgent(srv, llm, dict(CFG, pick_by_position=True))
    assert "order_pick" in agent.schema["properties"]["intent"]["enum"] and "order_pick" in agent.system
    assert agent.handle("我要左上角那顆紅色") == ["好的，夾左上角那顆紅色。"]
    run_until(w, lambda w: w.ex.state == "done")
    rep = agent.poll_reports()
    assert "[進度] 找到左上角那顆紅色積木，準備夾取…" in rep
    assert list(w.ex.delivered_blocks) == [1]                  # the red farthest from the base (+x)
    sent = [a["sent"] for r in agent.transcript if "attempts" in r for a in r["attempts"] if "sent" in a]
    assert sent[0]["args"]["pick"] == {"color": "red", "ref": "top_left"}


def test_pick_rejected_report():
    e = {"kind": "pick_rejected", "color": "red", "ref": "bottom_right", "reachable_left": 2}
    assert W.event(e) == "右下角那顆紅色積木在手臂範圍外，夾不到，已從需求拿掉這一顆。另外還有 2 顆夾得到。"


def test_pick_by_position_off_keeps_the_measured_schema_and_prompt():
    """pick_by_position off (configs/chat.yaml has it on since 2026-12-01): the model sees exactly what the
    utterance table was first measured with."""
    agent = ChatAgent(lambda *a, **k: {}, ReplayLLM([]), dict(CFG, pick_by_position=False))
    assert "order_pick" not in agent.schema["properties"]["intent"]["enum"]
    assert "pick_ref" not in agent.schema["properties"] and "order_pick" not in agent.system


DONE = {"active": True, "colors_in_scene": ["blue", "red", "yellow"], "state": "done",
        "ledger": {"revision": 2, "target": {"yellow": 1, "blue": 1}, "delivered": {"yellow": 1, "blue": 1},
                   "need": {}, "over": {}},
        "holding": None, "question": None, "placement": {"yellow": 1, "blue": 1}, "storage": {"blue": 1, "red": 1}}


def test_finals_chat_after_a_done_order_standby_and_free_questions():
    """11/30 on the real arm: a new 「我要…」 after a done order adds (no_return: nothing is taken back), 「好了，
    繼續」 at the standby continues, a free question is answered but never promises a motion."""
    a = plan(I("order_total", [("dark_green", 1)]), DONE, W, 8, "深綠", keep_delivered=True)
    assert a.args == {"counts": {"dark_green": 1}, "mode": "add"}      # 12/02: after a done order, send these too
    assert a.text == "好的，再送 深綠色 1。（取料前會再看一次桌面。）"
    a = plan(I("order_total", [("yellow", 1), ("blue", 1), ("dark_green", 1)]), DONE, W, 8, "要黃藍深綠",
             keep_delivered=True)
    assert a.args["mode"] == "add" and "再送 黃色 1、藍色 1、深綠色 1" in a.text
    a = plan(I("order_set", [("yellow", 1), ("blue", 1)]), DONE, W, 8, "黃藍各1", keep_delivered=True)
    assert a.args == {"counts": {"yellow": 1, "blue": 1}, "mode": "add"}   # 12/02: the blue was counted as delivered
    a = plan(I("order_total", [("red", 1)]), DONE, W, 8, "全部改成一顆紅色", keep_delivered=True)
    assert a.args["mode"] == "total"                           # said as the whole order
    assert plan(I("order_total", [("red", 1)]), DONE, W, 8, "我要一顆紅色").args["mode"] == "total"   # default
    wait = dict(DONE, state="waiting", waiting_operator=True)
    for said, intent in (("好了，繼續", "answer"), ("夾取", "clarify"), ("藍色拿走了", "status")):
        a = plan(I(intent), wait, W, 8, said)
        assert (a.kind, a.cmd, a.args) == ("send", "task_continue", {})
    assert "好了，繼續" in plan(I("answer", choice="return"), wait, W, 8, "放回去").text
    assert plan(I("order_add", [("red", 1)]), wait, W, 8, "好了，再加一顆紅色").cmd == "task_order"
    assert plan(I("order_add", [("blue", 1)]), wait, W, 8, "繼續夾藍色").cmd == "task_continue"   # 11/30: not +1
    assert plan(I("order_set", [("blue", 1)]), wait, W, 8, "好了，繼續").cmd == "task_continue"   # no colour said
    a = plan(I("reject", reply="無法直接控制機械臂，請使用「order_total」下單。"), DONE, W, 8)
    assert a.kind == "say" and "order_" not in a.text
    assert plan(I("clarify", reply="是指深綠色（dark_green）嗎？"), DONE, W, 8).text == "是指深綠色嗎？"
    assert plan(I("status"), DONE, W, 8).text.endswith("相機最近一次看到：米盤 黃色 1、藍色 1，粉盤 藍色 1、紅色 1。")
    assert plan(I("chat", reply="米盤上有一顆黃色和一顆藍色。"), DONE, W, 8).text == "米盤上有一顆黃色和一顆藍色。"
    assert "請直接下單" in plan(I("chat", reply="好的，我來幫你夾紅色。"), DONE, W, 8).text
    # 12/11 lab, qwen3.5: the answer came back as {"chat": ...} without an intent and was dropped for 「沒有理解」
    a = plan({"chat": "已交付藍色 1、紅色 1，還差柴犬玩偶 1。"}, DONE, W, 8, "what are you doing")
    assert (a.kind, a.reply, a.text) == ("say", "info", "已交付藍色 1、紅色 1，還差柴犬玩偶 1。")
    assert "chat" not in schema(list(CFG["colors"]), 8)["properties"]["intent"]["enum"]
    assert "chat" in schema(list(CFG["colors"]), 8, free_chat=True)["properties"]["intent"]["enum"]


def test_after_a_done_order_on_the_real_arm_a_new_sentence_is_a_new_order_not_a_replacement():
    """12/04 practice field: configs/chat.yaml no_return off, the real executor on; 「purple one」「one dog」 after a
    done order replaced it and every delivered colour became "over". The executor's no_return now keeps them."""
    real = dict(DONE, no_return=True)
    a = plan(I("order_total", [("red", 1)]), real, W, 8, "red one")
    assert a.args == {"counts": {"red": 1}, "mode": "add"} and a.text.startswith("好的，再送 紅色 1")
    a = plan(I("order_total", [("plush", 1)]), real, W, 8, "one dog")
    assert a.args == {"counts": {"plush": 1}, "mode": "add"}
    assert plan(I("order_total", [("red", 1)]), real, W, 8, "全部改成一顆紅色").args["mode"] == "total"
    assert plan(I("order_total", [("red", 1)]), DONE, W, 8, "red one").args["mode"] == "total"   # the simulator


def test_the_plush_is_one_toy_an_order_never_wants_two():
    """12/04 chat: the plush's delivery was not verified, 「one dog」 again was read as one more and the order wanted two
    plushes. There is one toy: the order keeps one and the reply says why."""
    pending = dict(ST, no_return=True, colors_in_scene=["plush", "red"],
                   ledger={"revision": 1, "target": {"plush": 1, "purple": 1}, "delivered": {"purple": 1},
                           "need": {"plush": 1}, "over": {}, "uncertain": {"plush": 1}})
    a = plan(I("order_add", [("plush", 1)]), pending, W, 8, "one dog")
    assert a.kind == "say" and a.reply == "info" and "只有一隻" in a.text and "繼續送" in a.text
    a = plan(I("order_add", [("plush", 1), ("red", 1)]), pending, W, 8, "one dog and one red")
    assert a.args == {"counts": {"red": 1}, "mode": "add"} and "只有一隻" in a.text
    done = dict(DONE, no_return=True, ledger={"revision": 2, "target": {"plush": 1}, "delivered": {"plush": 1},
                                              "need": {}, "over": {}})
    a = plan(I("order_total", [("plush", 1)]), done, W, 8, "one dog")
    assert a.kind == "say" and "已經送到米盤" in a.text
    assert plan(I("order_total", [("plush", 2)]), ST, W, 8, "兩隻狗狗").args["counts"] == {"plush": 1}


def test_guards_for_the_q4_misses_of_the_12_04_finals_test():
    """Both runs: a retrieval from the beige tray became a pick from the pink one; an off-task request got a polite
    answer instead of a refusal."""
    real = dict(DONE, no_return=True)
    a = plan(I("order_pick", [("blue", 1)], pick_ref="top_left"), real, W, 8, "把米盤上的藍色拿回來")
    assert a.kind == "say" and a.reply == "reject" and "不會再拿回來" in a.text
    assert plan(I("order_total", [("blue", 1)]), real, W, 8, "take the blue back from the beige tray").reply == "reject"
    assert plan(I("order_total", [("blue", 1)]), real, W, 8, "再拿一顆藍色").kind == "send"    # not a retrieval
    a = plan(I("chat", reply="我是積木分揀機械臂的任務助理。"), DONE, W, 8, "幫我泡一杯咖啡")
    assert a.reply == "reject" and "做不到" in a.text
    assert plan(I("chat", reply="我是任務助理。"), DONE, W, 8, "你是誰").reply == "info"


def test_an_order_spelled_out_clause_by_clause_keeps_the_counts_as_said():
    """12/04 finals combinations, Q4: the plush dropped from a five-part order, and 「黃色先放」 counted as one more."""
    a = plan(I("order_total", [("dark_green", 3), ("purple", 1), ("yellow", 1), ("blue", 2)]), ST, W, 8,
             "一隻柴犬，三個深綠，一個紫色，一個黃色，兩個藍色，深綠色先放")
    assert a.args["counts"] == {"dark_green": 3, "plush": 1, "purple": 1, "yellow": 1, "blue": 2}
    assert next(iter(a.args["counts"])) == "dark_green"          # placed first as said
    a = plan(I("order_total", [("yellow", 3), ("light_green", 1), ("blue", 2), ("dark_green", 3)]), ST, W, 8,
             "我要一個淺綠、兩個藍色、三個深綠、兩個黃色，黃色先放")
    assert a.args["counts"] == {"yellow": 2, "light_green": 1, "blue": 2, "dark_green": 3}
    # not plain: left to the model and the other guards
    assert plan(I("order_total", [("blue", 2), ("red", 1)]), ST, W, 8, "two blue one red, red first").args["counts"] \
        == {"red": 1, "blue": 2}
    assert plan(I("order_add", [("red", 1)]), ST, W, 8, "再加一顆紅色").args == {"counts": {"red": 1}, "mode": "add"}
    assert plan(I("order_total", [("red", 10)]), ST, W, 8, "我要十顆紅色").reply == "reject"


def test_the_occluded_question_is_answered_by_the_program():
    from agentic_sim.chat.intent import quick_turn
    q = {"id": 5, "kind": "occluded", "options": ["cleared"], "where": {"tray": "beige", "xy": [0.19, -0.23]}}
    st = dict(ST, question=q, state="waiting")
    for text in ("不是手，繼續", "繼續", "好了"):
        d = quick_turn(text, st, W, shown=5)
        assert d["choice"] == "cleared" and d["question_id"] == 5
        assert plan(d, st, W, 8, text).args == {"id": 5, "choice": "cleared"}
    assert quick_turn("現在做到哪", st, W, shown=5) is None


def test_guards_for_the_phrasings_the_q4_model_got_wrong_every_time():
    """11/30 finals semantic test (configs/chat/finals_utterances.yaml): misses repeated 2/2 are fixed in the program."""
    from agentic_sim.chat.intent import carry_pick_ref
    a = plan(I("order_set", [("red", 1)]), DONE, W, 8, "全部改成一顆紅色", keep_delivered=True)
    assert a.args == {"counts": {"red": 1}, "mode": "total"}
    assert plan(I("order_set", [("blue", 2)]), ST, W, 8, "不對，是兩顆藍色").args["mode"] == "total"
    assert plan(I("order_set", [("red", 2)]), ST, W, 8, "紅色只要兩顆就好").args["mode"] == "set"   # unchanged
    q = {"id": 2, "kind": "shortage", "options": ["substitute", "reduce", "wait"], "missing": {"blue": 1},
         "available": {"red": 2, "yellow": 1}, "delivered": {"red": 1, "blue": 1}, "text": ""}
    short = dict(ST, question=q, state="waiting")
    a = plan(I("order_total", [("yellow", 1)]), short, W, 8, "用黃的")
    assert (a.cmd, a.args) == ("task_answer", {"id": 2, "choice": "substitute", "color": "yellow"})
    assert plan(I("order_add", [("yellow", 1)]), short, W, 8, "再加一顆黃色").cmd == "task_order"
    a = plan(I("order_pick", [("blue", 1)], pick_ref="nearest"), DONE, W, 8, "第二顆藍色")
    assert a.kind == "say" and a.reply == "ask" and "最左邊" in a.text
    d = carry_pick_ref(I("order_set", [("blue", 1)], pick_ref=None), "藍色", "我要最左邊那顆", W)
    assert (d["intent"], d["pick_ref"], d["items"]) == ("order_pick", "leftmost", [{"color": "blue", "count": 1}])
    assert carry_pick_ref(I("order_set", [("blue", 1)]), "藍色", "我要兩顆紅色", W)["intent"] == "order_set"
    st3 = dict(DONE, storage_blocks=[{"block": 1, "color": "blue", "xy": [0.23, 0.12], "reachable": True},
                                     {"block": 2, "color": "blue", "xy": [0.28, 0.16], "reachable": True}],
               pick_frame={"up": [1, 0], "left": [0, 1], "tie_m": 0.015}, pan_xy=[0.023, 0.021])
    a = plan(I("order_pick", [("blue", 1)], pick_ref="bottom_left"), st3, W, 8, "下面那顆藍色")
    assert a.args["pick"] == {"color": "blue", "ref": "nearest"}
    a = plan(I("chat", reply="好的，我會加快處理速度。"), DONE, W, 8, "轉快一點")
    assert a.reply == "reject" and "做不到" in a.text


def test_finals_notes_for_a_dropped_delivered_colour_and_an_unseen_delivery():
    a = plan(I("order_set", [("red", 0), ("yellow", 1)]), dict(DONE, ledger=dict(DONE["ledger"],
             target={"red": 1}, delivered={"red": 1})), W, 8, "紅色改成黃色", keep_delivered=True)
    assert "紅色 1 已經在米盤，手臂不會夾回" in a.text
    e = {"kind": "task_done", "placement": {"blue": 2}, "ledger": {"delivered": {"blue": 2, "light_green": 1}}}
    assert "相機在米盤沒看到：淺綠色 1" in W.event(e)


def test_colours_the_user_never_named_are_asked_back():
    """2026-12-01, qwen3.5:9b on Ollama: 「我要四顆，順序都可以」 was sent as one blue, one red and one yellow, and
    「我要最左邊那顆」 as a blue one. No colour the user did not name is sent."""
    guess = I("order_total", [("blue", 1), ("red", 1), ("yellow", 1)])
    a = plan(guess, dict(EMPTY_ST, storage={"red": 2, "blue": 2, "yellow": 1}), W, 8, "我要四顆，順序都可以")
    assert a.kind == "say" and a.reply == "ask"
    assert a.text == "要哪些顏色、各幾顆？目前看到備料盤有 紅色 2、藍色 2、黃色 1（共 5 顆）。"
    assert plan(guess, EMPTY_ST, W, 8, "全部都要").text == "要哪些顏色、各幾顆？"          # nothing seen in the tray yet
    assert plan(guess, EMPTY_ST, W, 8, "每種顏色各一顆").kind == "send"                  # every colour, said so
    assert plan(guess, EMPTY_ST, W, 8, "一藍一紅一黃").kind == "send"
    more = I("order_total", [("red", 2), ("blue", 2), ("yellow", 1)])               # 「各」 with colours named
    assert plan(more, EMPTY_ST, W, 8, "紅的跟藍的各來兩顆").kind == "say"             # yellow was not said
    assert plan(more, EMPTY_ST, W, 8, "紅的跟藍的各來兩顆，黃色一顆就好").kind == "send"
    two = dict(ST, ledger=dict(ST["ledger"], target={"red": 1, "blue": 2}))
    assert plan(I("order_add", [("blue", 1)]), two, W, 8, "再加一顆").text == "要追加哪個顏色、幾顆？"
    assert plan(I("order_add", [("red", 1)]), ST, W, 8, "再加一顆").kind == "send"     # the order's only colour
    assert plan(I("order_total", [("red", 4)]), ST, W, 8, "我要四顆").kind == "say"     # a new order: not assumed
    a = plan(I("order_pick", [("blue", 1)], pick_ref="leftmost"), EMPTY_ST, W, 8, "我要最左邊那顆")
    assert a.kind == "say" and a.reply == "ask" and "哪個顏色" in a.text
    # the turn that completes an ask-back may use what was said before it
    assert plan(I("order_add", [("blue", 2)]), two, W, 8, "兩顆").kind == "say"
    assert plan(I("order_add", [("blue", 2)]), two, W, 8, "兩顆", context="再來幾顆藍色").kind == "send"


def test_an_english_order_keeps_the_colours_it_names_and_the_one_first():
    """12/03 rehearsal: 「two blue one red, red first」 was asked back (the colours were in English, so the guard of
    12/01 took them as never said); 「兩藍一紅，紅色先」 sent the order without red first."""
    o = I("order_total", [("blue", 2), ("red", 1)])
    for text in ("two blue one red, red first", "兩藍一紅，紅色先", "Two BLUE, one red. Red first"):
        a = plan(o, EMPTY_ST, W, 8, text)
        assert (a.kind, a.text) == ("send", "好的，要 紅色 1、藍色 2，紅色先放。")
    assert plan(I("order_total", [("blue", 1), ("red", 1)]), EMPTY_ST, W, 8, "give me two, any order").kind == "say"
    assert plan(o, ST, W, 8, "兩藍一紅").text.startswith("好的，需求改為")             # a change of an order

def test_a_shortage_answer_or_a_swap_is_taken_without_the_model():
    """12/03 finals rehearsal: cyan out of reach; 「換藍色」 (blue already in the order) got 「好的」 then a refusal,
    「黃色好了」 after 「等補料」 a status report. The program reads them: a colour named = substitute, 「等」 = wait;
    after 「等補料」 (no question) 「換成黃色」 swaps the missing colour."""
    from agentic_sim.chat.intent import quick_turn
    q = {"id": 1, "kind": "shortage", "options": ["substitute", "wait"], "missing": {"cyan": 1},
         "substitute_candidates": ["blue", "yellow", "purple"]}
    st = dict(ST, question=q, ledger=dict(ST["ledger"], target={"blue": 1, "cyan": 1}, need={"cyan": 1}))
    assert quick_turn("換藍色", st, W, 1)["substitute_color"] == "blue"
    assert quick_turn("黃色好了", st, W, 1)["choice"] == "substitute"
    assert quick_turn("等補料", st, W, 1)["choice"] == "wait"
    assert quick_turn("換藍色", st, W, None) is None              # the question was not on screen: the usual path
    assert quick_turn("青色", st, W, 1) is None                   # the missing colour itself: the model reads it
    assert quick_turn("兩顆藍色", st, W, 1) is None               # a count: an order
    a = plan(quick_turn("換藍色", st, W, 1), st, W, 8, "換藍色")
    assert (a.kind, a.args) == ("send", {"id": 1, "choice": "substitute", "color": "blue"})
    no = dict(q, substitute_candidates=["yellow"])
    assert plan(quick_turn("換藍色", dict(st, question=no), W, 1), dict(st, question=no), W, 8, "換藍色").reply == "ask"
    waiting = dict(st, question=None, state="waiting", holding=None)
    a = quick_turn("黃色好了", waiting, W, None)
    assert (a.kind, a.args) == ("send", {"counts": {"cyan": 0, "yellow": 1}, "mode": "set"})
    assert quick_turn("黃色好了", dict(waiting, state="running", skill={"name": "pick"}), W, None) is None

TRAY4 = dict(EMPTY_ST, storage={"red": 2, "blue": 1, "yellow": 1})


def test_a_count_equal_to_the_tray_or_all_takes_the_whole_tray():
    """「我要四顆，順序都可以」 with four blocks in the storage tray, 「全部都要」: the program orders the tray as it was
    last seen (the model is not told the counts), whether the model guessed colours or asked which ones."""
    guess = I("order_total", [("blue", 4)])
    asks = I("clarify", reply="請問這四顆積木要什麼顏色？")
    for text, intent in (("我要四顆，順序都可以", guess), ("我要四顆", asks), ("全部都要", guess), ("全部", asks),
                         ("我要 4 個，顏色都可以", guess)):
        a = plan(intent, TRAY4, W, 8, text)
        assert (a.kind, a.cmd, a.args) == ("send", "task_order", {"counts": {"red": 2, "blue": 1, "yellow": 1},
                                                                  "mode": "total"}), text
        assert a.text == "好的，備料盤的 4 顆都要：紅色 2、藍色 1、黃色 1。"
    for text, intent in (("我要三顆", guess), ("我要三顆", asks),              # not the whole tray: which ones?
                         ("全部都不要了", guess), ("全部都要嗎", guess),        # not wanted / a question
                         ("我要四顆綠色的", asks), ("四顆黑的", asks),          # a colour was said
                         ("我要第四顆", guess), ("我要最左邊四顆", guess),      # a position
                         ("我要四顆", I("clarify", reply="要放到哪裡？")),      # the model asked about something else
                         ("我要四顆", I("reject", reply="做不到。"))):
        assert plan(intent, TRAY4, W, 8, text).kind == "say", text
    assert plan(guess, EMPTY_ST, W, 8, "我要四顆").kind == "say"               # the tray was not seen yet
    held = dict(TRAY4, question=dict(HELD, id=1), holding={"block": 1, "color": "red"})
    assert plan(guess, held, W, 8, "全部都要").kind == "say"                   # a question is open
    # 「紅色還是藍色？」→「都要」 is those two, not the tray
    both = plan(I("order_total", [("red", 1), ("blue", 1)]), TRAY4, W, 8, "都要", context="我要一顆\n請問要紅色還是藍色？")
    assert both.args == {"counts": {"red": 1, "blue": 1}, "mode": "total"}
    # what was delivered and what is in the hand stay in the order, so what is still needed is exactly the tray
    going = dict(TRAY4, active=True, state="running", holding={"block": 0, "color": "blue"},
                 ledger={"revision": 1, "target": {"red": 1, "blue": 1}, "delivered": {"red": 1}, "need": {"blue": 1},
                         "over": {}})
    a = plan(guess, going, W, 8, "剩下的全部都要")
    assert a.args == {"counts": {"red": 3, "blue": 2, "yellow": 1}, "mode": "total"}
    assert Ledger.compose(going["ledger"]["target"], a.args["counts"], "total") == {"red": 3, "blue": 2, "yellow": 1}
    many = dict(EMPTY_ST, storage={"red": 9})
    assert plan(guess, many, W, 8, "全部都要").reply == "reject"               # above the cap per colour


def test_ask_back_context_in_a_dialogue():
    srv = StubServer(dict(EMPTY_ST, storage={"red": 2, "blue": 2, "yellow": 1}))
    guess = I("order_total", [("blue", 1), ("red", 1), ("yellow", 1)])
    green = I("order_total", [("dark_green", 1)])
    agent = ChatAgent(srv, ReplayLLM([guess, guess, guess, I("clarify", reply="請問您要淺綠色還是深綠色？"),
                                      green, green]), CFG)
    assert agent.handle("我要四顆，順序都可以") == ["要哪些顏色、各幾顆？目前看到備料盤有 紅色 2、藍色 2、黃色 1（共 5 顆）。"]
    assert agent.handle("隨便")[0].startswith("要哪些顏色") and not srv.sent      # the tray listing names nothing
    assert agent.handle("全部都要") == ["好的，備料盤的 5 顆都要：紅色 2、藍色 2、黃色 1。"]
    assert srv.sent[-1]["counts"] == {"red": 2, "blue": 2, "yellow": 1} and agent.asked == ""
    agent.handle("我要綠色的")                     # the model's own either / or question ...
    agent.handle("深的")                           # ... is completed by this
    assert len(srv.sent) == 2 and srv.sent[-1]["counts"] == {"dark_green": 1}
    assert agent.handle("深的")[0].startswith("要哪些顏色") and len(srv.sent) == 2   # no question before it: a guess



def test_replacing_what_is_missing_is_the_shortage_answer_also_with_a_count():
    """2026-12-01, finals scene on qwen3.5:9b: with one purple short, 「剩下一顆改成深綠色」 came back as order_set
    {purple: 0, dark_green: 1}. It was sent as an order (the 「一顆」 kept it from being read as the answer): the
    delivered purple became an over-delivery and the arm took it back. It is the answer substitute."""
    q = {"id": 1, "kind": "shortage", "options": ["substitute", "wait"], "missing": {"purple": 1},
         "available": {"dark_green": 1}, "delivered": {"purple": 1, "orange": 1}, "text": ""}
    st = dict(ST, state="waiting", question=q, colors_in_scene=["dark_green", "orange", "purple"],
              ledger={"revision": 1, "target": {"purple": 2, "orange": 1}, "delivered": {"purple": 1, "orange": 1},
                      "need": {"purple": 1}, "over": {}})
    said = I("order_set", [("purple", 0), ("dark_green", 1)])
    for text in ("剩下一顆改成深綠色", "剩下那顆改成深綠色", "缺的那一顆換成深綠色", "用深綠的"):
        a = plan(said, st, W, 8, text)
        assert (a.cmd, a.args) == ("task_answer", {"id": 1, "choice": "substitute", "color": "dark_green"}), text
    # still orders of their own: an addition, a count that is not the missing one, no word of replacing
    assert plan(I("order_add", [("dark_green", 1)]), st, W, 8, "再加一顆深綠色").cmd == "task_order"
    assert plan(I("order_set", [("dark_green", 2)]), st, W, 8, "換成兩顆深綠色").cmd == "task_order"
    assert plan(I("order_add", [("dark_green", 1)]), st, W, 8, "我要一顆深綠色").cmd == "task_order"



def test_an_order_larger_than_the_tray_says_so_and_is_still_sent():
    """Said before the arm starts (2026-12-01: 「四顆紅色、一顆藍色」 with two reds in the tray was only noticed
    after both were delivered). The tray is as last seen, so the order is not held back."""
    st = dict(EMPTY_ST, storage={"red": 2, "blue": 3, "yellow": 2}, placement={})
    a = plan(I("order_total", [("red", 4), ("blue", 1)]), st, W, 8, "四顆紅色、一顆藍色")
    assert (a.kind, a.args) == ("send", {"counts": {"red": 4, "blue": 1}, "mode": "total"})
    assert a.text == "好的，要 紅色 4、藍色 1。（上次看桌面時備料盤只有紅色 2 顆，取料前會再看一次桌面；不夠會再問你。）"
    assert plan(I("order_total", [("red", 2), ("blue", 1)]), st, W, 8, "兩紅一藍").text == "好的，要 紅色 2、藍色 1。"
    # what is delivered and what is in the hand count toward the order
    going = dict(st, active=True, state="running", storage={"red": 1}, placement={"red": 1},
                 holding={"block": 1, "color": "red"},
                 ledger={"revision": 1, "target": {"red": 2}, "delivered": {"red": 1}, "need": {"red": 1}, "over": {}})
    assert "會缺" not in plan(I("order_add", [("red", 1)]), going, W, 8, "再加一顆紅色").text      # 3 = 1 + 1 held + 1
    assert "備料盤只有紅色 2 顆" in plan(I("order_add", [("red", 2)]), going, W, 8, "再加兩顆紅色").text
    # an empty storage tray with blocks already delivered is known to be empty; nothing seen at all is not judged
    empty = dict(going, storage={}, holding=None, placement={"red": 2},
                 ledger=dict(going["ledger"], delivered={"red": 2}, need={}))
    assert "備料盤只有藍色 0 顆" in plan(I("order_add", [("blue", 1)]), empty, W, 8, "再加一顆藍色").text
    assert "會缺" not in plan(I("order_total", [("red", 4)]), EMPTY_ST, W, 8, "四顆紅色").text
    # a colour the scene does not have at all keeps its own note
    a = plan(I("order_total", [("purple", 1), ("red", 3)]), st, W, 8, "一紫三紅")
    assert "取料前會再看一次桌面" in a.text and "備料盤只有紅色 2 顆" in a.text and "紫色 0" not in a.text
    assert a.text.count("再看一次") == 1      # 12/08: one note, not two (a colour not seen and one short)



# ---- Codex cross-exam of b9f9603 (2026-12-01): three cases that went wrong ------------------------------------
def test_take_all_keeps_a_block_that_is_set_down_but_not_verified_yet():
    """Between the release and the verification the block is in neither the hand nor the ledger. 「剩下的全部都要」
    then ordered only the storage tray, and the block just delivered was taken back as an over-delivery."""
    w = FakeWorld(["red", "blue"])
    w.ex.order({"red": 1})
    w.run(lambda w: w.ex.skill is not None and w.ex.skill.name == "place" and w.ex.holding is None
          and w.ex.skill.phase in ("release", "retreat", "verify"))
    st = {"active": True, **w.ex.view(), **w.ex.pick_view()}
    assert st["ledger"]["delivered"] == {} and st["placement"] == {"red": 1} and st["storage"] == {"blue": 1}
    a = plan(I("order_total", [("blue", 1)]), st, W, 8, "剩下的全部都要")
    assert a.args == {"counts": {"blue": 1, "red": 1}, "mode": "total"}
    w.ex.order(a.args["counts"], a.args["mode"])
    w.run(lambda w: w.ex.state == "done" or w.ex.question is not None)
    assert not [e for e in w.ex.events if e["kind"] == "over_delivery"]
    assert w.placed() == {"red": 1, "blue": 1} and w.ex.ledger.snapshot()["delivered"] == {"red": 1, "blue": 1}


def test_take_all_keeps_a_block_delivered_anyway_that_is_not_verified_yet():
    """The same moment on the other way into the placement tray: a held block the order no longer needs, answered
    「照樣送出」 (place with purpose deliver_extra). Left out of the order it was taken back as well."""
    w = FakeWorld(["red", "blue"])
    w.ex.order({"red": 1})
    w.run(lambda w: w.ex.holding is not None and w.ex.skill is not None and w.ex.skill.name == "place")
    w.ex.order({"blue": 1})
    w.run(lambda w: w.ex.question is not None)
    w.ex.answer(w.ex.question["id"], "deliver")
    w.run(lambda w: w.ex.skill is not None and w.ex.skill.name == "place" and w.ex.holding is None)
    st = {"active": True, **w.ex.view(), **w.ex.pick_view()}
    assert st["skill"]["purpose"] == "deliver_extra" and st["ledger"]["delivered"] == {}
    a = plan(I("order_total", [("blue", 1)]), st, W, 8, "剩下的全部都要")
    assert a.args == {"counts": {"blue": 1, "red": 1}, "mode": "total"}
    w.ex.order(a.args["counts"], a.args["mode"])
    w.run(lambda w: w.ex.state == "done" or w.ex.question is not None)
    assert not [e for e in w.ex.events if e["kind"] == "over_delivery"]
    assert w.placed() == {"red": 1, "blue": 1} and w.ex.ledger.snapshot()["delivered"] == {"red": 1, "blue": 1}


def test_take_all_does_not_order_a_block_the_ledger_will_never_count():
    """A red that already lies in the placement tray without being delivered by this task (left there, put there by
    hand): counting it made an order that ended in a shortage question for a red the tray already held."""
    w = FakeWorld(["red", "blue"])
    slot = w.ex.cfg["placement_slots"][-1]
    w.blocks[0] = np.array([slot[0], slot[1], w.floor_z(np.array([slot[0], slot[1], 0.0]))])
    for _ in range(5):
        w.step()
    st = {"active": True, **w.ex.view(), **w.ex.pick_view()}
    assert st["ledger"]["delivered"] == {} and st["placement"] == {"red": 1} and st["skill"] is None
    a = plan(I("order_total", [("blue", 1)]), st, W, 8, "剩下的全部都要")
    assert a.args == {"counts": {"blue": 1}, "mode": "total"}
    w.ex.order(a.args["counts"], a.args["mode"])
    w.run(lambda w: w.ex.state == "done" or w.ex.question is not None)
    assert w.ex.state == "done" and w.ex.question is None and w.ex.ledger.snapshot()["delivered"] == {"blue": 1}


def test_a_change_of_the_whole_order_is_not_the_shortage_answer():
    q = {"id": 1, "kind": "shortage", "options": ["substitute", "wait"], "missing": {"purple": 1},
         "available": {"dark_green": 1}, "delivered": {"purple": 1, "orange": 1}, "text": ""}
    st = dict(ST, state="waiting", question=q, colors_in_scene=["dark_green", "orange", "purple"],
              ledger={"revision": 1, "target": {"purple": 2, "orange": 1}, "delivered": {"purple": 1, "orange": 1},
                      "need": {"purple": 1}, "over": {}})
    said = I("order_total", [("dark_green", 1)])
    a = plan(said, st, W, 8, "全部改成一顆深綠色")
    assert (a.cmd, a.args) == ("task_order", {"counts": {"dark_green": 1}, "mode": "total"})
    a = plan(said, st, W, 8, "整張改成一顆深綠色")          # 「整張」 is the whole order too: no keep question
    assert (a.cmd, a.args) == ("task_order", {"counts": {"dark_green": 1}, "mode": "total"})
    plain = dict(ST, ledger=dict(ST["ledger"], target={"red": 3}))        # no question open
    assert plan(I("order_total", [("blue", 2)]), plain, W, 8, "整張改成兩顆藍色").args == {"counts": {"blue": 2}, "mode": "total"}
    assert "要保留嗎" in plan(I("order_total", [("blue", 2)]), plain, W, 8, "改成兩顆藍色").text      # still asked
    assert plan(said, st, W, 8, "剩下一顆改成深綠色").cmd == "task_answer"          # what the count rule is for


def test_keep_answered_with_the_whole_order_is_sent():
    """「改成兩顆藍色」 → the program asks 「原本的紅色要保留嗎？」 → 「保留」. The model may give the whole order back
    (red 3, blue 2): red is the colour the question was about, not a guess."""
    for second, sent in ((I("order_total", [("red", 3), ("blue", 2)]), {"counts": {"red": 3, "blue": 2}, "mode": "total"}),
                         (I("order_set", [("blue", 2)]), {"counts": {"blue": 2}, "mode": "set"})):
        srv = StubServer(dict(ST))
        agent = ChatAgent(srv, ReplayLLM([I("order_total", [("blue", 2)]), second]), CFG)
        assert "要保留嗎" in agent.handle("改成兩顆藍色")[0] and not srv.sent
        agent.handle("保留")
        assert [{k: s[k] for k in ("counts", "mode")} for s in srv.sent] == [sent]


def test_a_colour_missing_from_the_last_look_is_looked_for_again_before_saying_no():
    """The real arm knows the table from its last D455 look (12/02: blocks laid out after the server started; 「最左邊
    那顆紅色」 got 「場景裡沒有」). The chat looks again once, then plans with the new state."""
    seen = {"scan": 0}
    empty = {"active": False, "colors_in_scene": [], "storage": {},
             "ledger": {"revision": 0, "target": {}, "delivered": {}, "need": {}, "over": {}}}
    reds4 = dict(load("configs/chat/utterances.yaml")["presets"]["reds4"], active=False)
    sent = []

    def call(cmd, **args):
        if cmd == "scan":
            seen["scan"] += 1
            return {}
        if cmd == "task_state":
            return reds4 if seen["scan"] else empty
        sent.append((cmd, args))
        return {"queued": True}
    llm = ReplayLLM({"最左邊那顆紅色": I("order_pick", [("red", 1)], pick_ref="leftmost")})
    out = ChatAgent(call, llm, CFG).handle("最左邊那顆紅色")
    assert seen["scan"] == 1 and sent and sent[0][1]["pick"] == {"color": "red", "ref": "leftmost"}, out

    def no_scan(cmd, **args):                         # a simulator: no scan command, the reply stands
        if cmd == "scan":
            raise RuntimeError("unknown command")
        return empty
    llm = ReplayLLM({"最左邊那顆紅色": I("order_pick", [("red", 1)], pick_ref="leftmost")})
    assert ChatAgent(no_scan, llm, CFG).handle("最左邊那顆紅色") == ["場景裡沒有紅色積木。"]


def test_a_position_pick_with_another_colour_and_the_users_position_word():
    """12/02 on the real arm: 「上面那顆藍色和一顆紫色」 was asked back; 「最上面那顆藍色」 was confirmed as 最遠."""
    reds4 = load("configs/chat/utterances.yaml")["presets"]["reds4"]
    from agentic_sim.chat.intent import said_where
    a = plan(I("order_pick", [("red", 1), ("yellow", 1)], pick_ref="leftmost"), reds4, W, 8, "最左邊那顆紅色和一顆黃色")
    assert a.kind == "send" and a.args["pick"] == {"color": "red", "ref": "leftmost"}
    # a pick order adds that one block only (the executor refuses more, 12/03): the yellow is a second command
    assert a.args["counts"] == {"red": 1} and a.then == [("task_order", {"counts": {"yellow": 1}, "mode": "add"})]
    assert a.text.endswith("，再加 黃色 1。")
    two = dict(reds4, storage_blocks=reds4["storage_blocks"] + [dict(reds4["storage_blocks"][0], color="yellow")])
    b = plan(I("order_pick", [("red", 1), ("yellow", 1)], pick_ref="leftmost"), two, W, 8,
             "最左邊那顆紅色和最右邊那顆黃色")
    assert b.kind == "send" and b.args["pick"] == {"color": "red", "ref": "leftmost"} and b.args["counts"] == {"red": 1}
    assert b.then == [("task_order", {"counts": {"yellow": 1}, "mode": "add", "pick": {"color": "yellow", "ref": "rightmost"}})]
    assert said_where("farthest", "最上面那顆藍色") == "最上面" and said_where("farthest", "最遠的藍色") == "最遠"


def test_pick_target_instead_report():
    e = {"kind": "pick_target", "color": "blue", "ref": "leftmost", "instead_of": 3}
    assert W.progress(e) == "最左邊那顆藍色積木在手臂範圍外，改夾範圍內最左邊那顆，準備夾取…"
    assert W.progress({"kind": "pick_target", "color": "blue", "ref": "leftmost"}) == "找到最左邊那顆藍色積木，準備夾取…"
