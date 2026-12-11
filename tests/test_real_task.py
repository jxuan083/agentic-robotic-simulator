"""The task executor on the real-arm adapter (agentic_sim.real_task) with a simulated table (FakeArm)."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_sim.real_task.arm import FakeArm  # noqa: E402
from agentic_sim.real_task.session import RealHandler, RealSession  # noqa: E402
from agentic_sim.real_task.tracker import Tracker  # noqa: E402

FINALS = [{"color": "blue", "x": 0.20, "y": 0.10}, {"color": "blue", "x": 0.26, "y": 0.18},
          {"color": "red", "x": 0.22, "y": 0.15}, {"color": "yellow", "x": 0.30, "y": 0.12}]


def run_until(session, cond, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        session.step()
        if cond():
            return True
        time.sleep(0.002)
    return False


def kinds(session):
    return [e["kind"] for e in session.task.ex.events]


def test_tracker_keeps_ids_and_takes_restocked_blocks():
    t = Tracker()
    t.update([{"color": "red", "tray": "pink", "x": 0.2, "y": 0.1, "z_top": 0.03}])
    t.update([{"color": "red", "tray": "pink", "x": 0.205, "y": 0.1, "z_top": 0.03}])
    assert t.colors == ["red"] and t.tray == ["storage"]
    t.update([])                                     # taken away
    assert t.tray == [None]
    t.update([{"color": "red", "tray": "pink", "x": 0.30, "y": 0.2, "z_top": 0.03}])   # restocked elsewhere
    assert t.colors == ["red"] and t.tray == ["storage"] and abs(t.pos[0][0] - 0.30) < 1e-9
    t.remove(0)                                      # taken off the gripper on site: the executor skips ID 0
    t.update([{"color": "red", "tray": "pink", "x": 0.30, "y": 0.2, "z_top": 0.03}])   # a red restocked there
    assert t.colors == ["red", "red"] and t.tray == [None, "storage"]


def test_finals_order_on_the_real_adapter_delivers_asks_on_shortage_and_substitutes():
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    assert h.cmd_task_state()["storage"] == {"blue": 2, "red": 1, "yellow": 1}
    h.cmd_task_order(counts={"red": 1, "blue": 2}, mode="total")
    removed = []

    def take_last_blue(e):        # the operator takes the last blue once one red and one blue are delivered
        if e["kind"] == "verified" and not removed and sum(e["ledger"]["delivered"].values()) == 2:
            removed.append(arm.remove("blue"))
    s.task.ex.hooks.append(take_last_blue)
    assert run_until(s, lambda: s.task.ex.question is not None)
    q = h.cmd_task_state()["question"]
    assert q["kind"] == "shortage" and q["missing"] == {"blue": 1} and "yellow" in q["substitute_candidates"]
    seq = s.task.ex.delivery_seq
    assert seq == ["red", "blue"]                    # red first (the order's first colour), then a blue
    h.cmd_task_answer(id=q["id"], choice="substitute", color="yellow")
    assert run_until(s, lambda: s.task.ex.state == "done")
    st = h.cmd_task_state()
    assert st["ledger"]["delivered"] == {"red": 1, "blue": 1, "yellow": 1}
    assert st["placement"] == {"red": 1, "blue": 1, "yellow": 1} and st["storage"] == {}
    assert arm.at_park()
    ev = h.cmd_task_events(since=0)["events"]
    assert [e["skill"] for e in ev if e["kind"] == "skill_start" and e["skill"] in ("pick", "place")] == \
        ["pick", "place"] * 3
    # each delivery lands in its own slot
    xs = sorted((round(b["x"], 2), round(b["y"], 2)) for b in arm.blocks)
    assert len(set(xs)) == 3


def test_between_blocks_the_arm_looks_from_the_start_pose_and_parks_only_at_the_end():
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    RealHandler(s, fake=True).cmd_task_order(counts={"red": 1, "blue": 2}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    # 12/01: a park trip before every look cost ~8 s of a ~36 s block
    assert arm.log.count("grasp") == 3 and arm.log[-1] == "park" and "park" not in arm.log[:-1]


def test_a_missed_grasp_is_retried_and_waiting_for_a_restock_picks_the_new_block():
    arm = FakeArm([{"color": "red", "x": 0.22, "y": 0.15}], seconds=0.01, misses=["red"])
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 2}, mode="total")
    assert run_until(s, lambda: s.task.ex.question is not None)
    assert s.task.ex.ledger.delivered == {"red": 1}
    assert [r["status"] for r in s.task.ex.results if r["skill"] == "pick"][:2] == ["failed", "succeeded"]
    q = s.task.ex.question
    h.cmd_task_answer(id=q["id"], choice="wait")
    time.sleep(0.05)
    h.cmd_fake_scene("add", "red", [0.28, 0.20])     # the operator restocks a red
    assert run_until(s, lambda: s.task.ex.state == "done")
    assert s.task.ex.ledger.delivered == {"red": 2}


def test_finals_standby_waits_for_the_operator_before_looking_again():
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None, standby_after=2)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1, "blue": 2}, mode="total")
    ex = s.task.ex
    assert run_until(s, lambda: ex.waiting_operator and ex.skill is None)
    assert ex.delivery_seq == ["red", "blue"] and arm.at_park()
    looks = ex.observations
    run_until(s, lambda: False, timeout=0.3)          # nothing happens while the operator works
    assert ex.observations == looks and ex.skill is None
    arm.remove("blue")                                # the shortage colour is taken away at standby
    assert h.cmd_task_state()["waiting_operator"]
    h.cmd_task_continue(request_id="chat-1")                 # the chat's 「好了，繼續」 carries a request id
    assert run_until(s, lambda: ex.question is not None)
    assert ex.question["kind"] == "shortage" and ex.question["missing"] == {"blue": 1}
    assert "waiting_operator" in kinds(s) and "standby_reached" in kinds(s)


def test_plush_order_goes_to_the_plush_pick_and_its_own_slot():
    """11/28: the plush in the pink tray is in storage, is ordered like a colour, picked with the arm's plush method
    (program by default since 11/30, "act" with a checkpoint) and placed at P0; blocks go by the program into P1-P4."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    from agentic_sim.real_task.arm import FAKE_PLUSH_AT, FAKE_PLUSH_SLOT

    arm = FakeArm(FINALS + [{"color": "plush", "x": FAKE_PLUSH_AT[0], "y": FAKE_PLUSH_AT[1], "yaw": 0.4}],
                  seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    assert h.cmd_task_state()["storage"]["plush"] == 1
    h.cmd_task_order(counts={"plush": 1, "red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    starts = [e for e in s.task.ex.events if e["kind"] == "skill_start" and e["skill"] == "pick"]
    assert {e["color"]: e["method"] for e in starts} == {"plush": "program", "red": "program"}
    places = {e["color"]: e["xy"] for e in s.task.ex.events if e["kind"] == "skill_start" and e["skill"] == "place"}
    assert places["plush"] == list(FAKE_PLUSH_SLOT) and places["red"] == list(arm.slots[0])
    words = Words(load(ROOT / "configs/chat.yaml")["colors"])
    line = words.progress(next(e for e in starts if e["color"] == "plush"))
    assert line.startswith("正在用程式夾取") and "柴犬玩偶" in line and "積木" not in line


def test_a_taken_plush_spot_stops_before_the_pick_and_goes_on_once_cleared(monkeypatch):
    """12/07: blocks left on P0; the arm picked the plush, then held it and asked for it to be taken off. The finals
    rule (nothing taken back); with returns on, the block on P0 is extra and the arm takes it back first."""
    monkeypatch.setenv("REAL_NO_RETURN", "1")
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    from agentic_sim.real_task.arm import FAKE_PLUSH_AT, FAKE_PLUSH_SLOT

    arm = FakeArm(FINALS + [{"color": "plush", "x": FAKE_PLUSH_AT[0], "y": FAKE_PLUSH_AT[1], "yaw": 0.4},
                            {"color": "yellow", "x": FAKE_PLUSH_SLOT[0], "y": FAKE_PLUSH_SLOT[1], "yaw": 0.0}],
                  seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"plush": 1}, mode="total")
    ex = s.task.ex
    assert run_until(s, lambda: "slot_busy" in kinds(s))
    assert not any(e["kind"] == "skill_start" and e["skill"] == "pick" for e in ex.events)
    words = Words(load(ROOT / "configs/chat.yaml")["colors"])
    # through the chat's event feed (12/08: slot_busy, late_verified, delivered_removed were left out of it)
    assert "清空" in words.event(next(e for e in h.cmd_task_events()["events"] if e["kind"] == "slot_busy"))
    assert arm.remove("yellow", tray="beige")
    assert run_until(s, lambda: ex.state == "done")
    assert kinds(s).count("slot_busy") == 1


def test_a_retried_grasp_keeps_its_number_and_the_standby_reaches_the_chat():
    """11/30 on the real arm: a miss then a success said 「第二顆」 for the first block; the standby event was not
    passed to the chat, so it said nothing while the arm waited."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    words = Words(load("configs/chat.yaml")["colors"])
    arm = FakeArm(FINALS, seconds=0.01, misses=("blue",))
    s = RealSession(arm, log=lambda *a: None, standby_after=1)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"blue": 2}, mode="total")
    assert run_until(s, lambda: s.task.ex.waiting_operator and s.task.ex.skill is None)
    ev = h.cmd_task_events(since=0)["events"]
    picks = [words.progress(e) for e in ev if e["kind"] == "skill_start" and e["skill"] == "pick"]
    assert picks == ["正在用程式夾取第一顆藍色積木…"] * 2          # missed, then the retry: still the first
    said = [words.event(e) for e in ev if e["kind"] == "waiting_operator"]
    assert said and "好了，繼續" in said[0]


def test_task_state_before_an_order_with_an_empty_storage_tray():
    """11/30: the pink tray empty, only placed blocks in the beige tray: task_state fell back to the simulator's scene
    config (KeyError 'block') and the chat page could not start."""
    arm = FakeArm([{"color": "blue", "x": 0.21, "y": -0.065}], seconds=0.01)
    h = RealHandler(RealSession(arm, log=lambda *a: None), fake=True)
    st = h.cmd_task_state()
    assert st["active"] is False and st["storage"] == {} and st["colors_in_scene"] == []
    assert st["placement"] == {"blue": 1}


def test_a_restarted_task_logs_to_its_own_file(tmp_path):
    """Thor 12/01: the chat page's restart opened the same event log for writing and the round before it was lost."""
    arm = FakeArm([{"color": "blue", "x": 0.21, "y": 0.065}], seconds=0.01)
    s = RealSession(arm, log=lambda *a: None, event_log=str(tmp_path / "real-1.jsonl"))
    s.start_task()
    s.task.ex.emit("round_time", seconds=1.0)
    s.stop_task()
    first = (tmp_path / "real-1.jsonl").read_text()
    s.start_task()
    s.stop_task()
    assert first and (tmp_path / "real-1.jsonl").read_text() == first and (tmp_path / "real-1-2.jsonl").exists()


def test_the_standby_counts_the_deliveries_of_this_round():
    """11/30: one yellow done, then 「兩藍一紅」: the standby came after its first blue (the yellow was counted)."""
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None, standby_after=2)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"yellow": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done") and not s.task.ex.waiting_operator
    h.cmd_task_order(counts={"yellow": 1, "blue": 2, "red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.waiting_operator and s.task.ex.skill is None)
    assert s.task.ex.delivery_seq == ["yellow", "blue", "blue"]       # two of this round, then the standby


def test_keyboard_operation_moves_one_step_at_a_time_blocks_orders_and_ends_at_park():
    """11/30: the chat page's 鍵盤操作 (agentic_sim.real_task.jog) on the fake arm."""
    import pytest
    arm = FakeArm(FINALS, seconds=0.05)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)

    def idle():
        end = time.monotonic() + 5
        while s.jog.busy and time.monotonic() < end:
            time.sleep(0.005)
        return h.cmd_jog_state()
    h.cmd_jog_start()
    st = idle()
    assert st["active"] and st["xyz_mm"] == [250, 0, 100] and arm.where == "start"
    with pytest.raises(RuntimeError, match="鍵盤操作中"):
        h.cmd_task_order(counts={"red": 1}, mode="total")
    h.cmd_jog_move(dx=10)
    with pytest.raises(RuntimeError, match="上一步還在動"):       # not queued while the arm moves
        h.cmd_jog_move(dx=10)
    assert idle()["xyz_mm"] == [260, 0, 100]
    with pytest.raises(RuntimeError, match="一步最多"):
        h.cmd_jog_move(dz=-95)
    s.jog.xyz[2] = 0.02
    with pytest.raises(RuntimeError, match="高度"):                   # the closed fingertips stay off the table
        h.cmd_jog_move(dz=-10)
    s.jog.xyz[2] = 0.10
    for _ in range(2):
        h.cmd_jog_move(dx=20)
        st = idle()
    assert st["error"] is None and st["xyz_mm"][0] == 300
    h.cmd_jog_move(dx=30)
    st = idle()
    assert st["error"] is None and st["xyz_mm"][0] == 330
    h.cmd_jog_move(dx=25)                       # beyond the fake reach (0.35 m): refused, the target stays
    st = idle()
    assert "到不了" in st["error"] and st["xyz_mm"][0] == 330
    h.cmd_jog_grip(open=False)
    assert idle()["grip_open"] is False
    h.cmd_jog_end()
    st = idle()
    assert not st["active"] and arm.at_park()
    h.cmd_task_order(counts={"red": 1}, mode="total")                  # the task runs again afterwards
    assert run_until(s, lambda: s.task.ex.state == "done")


def test_a_held_key_moves_until_release_or_the_dead_man_and_the_speed_is_capped():
    """11/30: hold to move (jog.hold, repeated by the page every 0.1 s); no repeat for KEEPALIVE_S -> stop."""
    from agentic_sim.real_task import jog as J
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)

    def idle(timeout=3):
        end = time.monotonic() + timeout
        while s.jog.busy and time.monotonic() < end:
            time.sleep(0.005)
        return h.cmd_jog_state()
    h.cmd_jog_start()
    idle()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.6:            # the page repeats while the key is down
        h.cmd_jog_hold(vx=20)
        time.sleep(0.1)
    h.cmd_jog_release()
    x = idle()["xyz_mm"][0]
    assert 260 <= x <= 266, x                      # ~0.6-0.7 s at 20 mm/s from 250
    t0 = time.monotonic()
    h.cmd_jog_hold(vy=500)                         # one press, then nothing: capped speed, stops by itself
    st = idle()
    assert time.monotonic() - t0 < J.KEEPALIVE_S + 0.2
    assert 0 < st["xyz_mm"][1] <= J.MAX_SPEED_MM_S * (J.KEEPALIVE_S + 0.05)
    h.cmd_jog_end()
    assert not idle()["active"] and arm.at_park()


def test_a_block_skipped_after_misses_is_tried_again_after_continue():
    """11/30: two misses skipped a blue that still lay in the tray; after the standby the chat asked for two blues."""
    arm = FakeArm(FINALS, seconds=0.01, misses=("blue", "blue"))
    s = RealSession(arm, log=lambda *a: None, standby_after=2)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"blue": 2, "red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.waiting_operator and s.task.ex.skill is None)
    st = h.cmd_task_state()
    assert [b["color"] for b in st["skipped_blocks"]] == ["blue"]          # still in the tray, on the map
    h.cmd_task_continue()
    assert run_until(s, lambda: s.task.ex.state == "done")
    assert h.cmd_task_state()["ledger"]["delivered"] == {"blue": 2, "red": 1}
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    rt = [e for e in h.cmd_task_events(since=0)["events"] if e["kind"] == "round_time"]
    assert len(rt) == 1 and rt[0]["delivered"] == 3
    assert Words(load("configs/chat.yaml")["colors"]).event(rt[0]).startswith("計時：這一輪交付 3 顆")


def test_a_shortage_question_parks_the_arm_before_anyone_restocks():
    """11/30: between blocks the arm rests at the start pose; a shortage question waited there with torque on."""
    arm = FakeArm([{"color": "red", "x": 0.22, "y": 0.15}], seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1, "blue": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.question is not None and s.task.ex.skill is None and arm.at_park())
    assert s.task.ex.question["kind"] == "shortage"


def test_a_slot_placed_into_stays_taken_when_a_look_misses_its_block():
    """11/30: the look before the yellow missed the red in P1, P1 looked free and the yellow went onto the red."""
    arm = FakeArm(FINALS, seconds=0.01)
    scan = arm.scan

    seen = []

    def missing_red_in_beige():           # the red is seen once in the beige tray (its landing check), then missed
        blocks, clear, reason = scan()
        red = [b for b in blocks if b["color"] == "red" and b["y"] < 0]
        seen.extend(red)
        return ([b for b in blocks if b not in red] if len(seen) > 1 else blocks), clear, reason
    arm.scan = missing_red_in_beige
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1, "blue": 2, "yellow": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    starts = [tuple(round(v, 3) for v in e["xy"]) for e in s.task.ex.events
              if e["kind"] == "skill_start" and e["skill"] == "place"]
    assert len(starts) == 4 and len(set(starts)) == 4          # four deliveries, four different slots


def test_an_out_of_reach_block_is_not_tried_and_the_question_says_so():
    """12/02: a dark green 42 cm out was tried twice (IK 無解), then the question said the tray had none left."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    arm = FakeArm([{"color": "red", "x": 0.40, "y": 0.10}], seconds=0.01)      # REACH_M 0.35
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.question is not None)
    q = s.task.ex.question
    assert q["kind"] == "shortage" and q["out_of_reach"] == {"red": 1}
    assert not [r for r in s.task.ex.results if r["skill"] == "pick"]
    assert "夾不到的位置" in Words(load("configs/chat.yaml")["colors"]).question(q)
    h.cmd_task_answer(id=q["id"], choice="wait")
    time.sleep(0.05)
    h.cmd_fake_scene("remove", "red")
    h.cmd_fake_scene("add", "red", [0.24, 0.12])     # the operator moves it inside the line
    assert run_until(s, lambda: s.task.ex.state == "done")
    assert s.task.ex.ledger.delivered == {"red": 1}
    slots = h.cmd_task_state()["slots"]                 # the chat map's beige slots
    assert slots[0] == {"name": "P1", "color": "red"} and all(x["color"] is None for x in slots[1:])


def test_a_block_missed_twice_is_named_in_the_question_and_tried_again_after_wait():
    """12/02: after two misses the question said the tray had no blue left, while the blue still lay there."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    arm = FakeArm([{"color": "red", "x": 0.22, "y": 0.15}], seconds=0.01, misses=["red", "red"])
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.question is not None)
    q = s.task.ex.question
    assert q["kind"] == "shortage" and q["missed"] == {"red": 1}
    assert "none left" not in q["text"] and "missed twice: 1 red" in q["text"]     # 12/04: it said "none left"
    assert "夾了兩次沒夾到，還在粉盤上" in Words(load("configs/chat.yaml")["colors"]).question(q)
    h.cmd_task_answer(id=q["id"], choice="wait")          # straightened: the same block is tried again
    assert run_until(s, lambda: s.task.ex.state == "done")
    assert s.task.ex.ledger.delivered == {"red": 1}


def _place_once_elsewhere(arm, color, where):
    """The first place of `color` does not land in its slot: the block ends at where(held) (a slip, a fall)."""
    place, done = arm.place, []

    def place_(xy, phase=None):
        if arm.held is not None and arm.held["color"] == color and not done:
            done.append(xy)
            arm._move("slot", phase, "transport")
            with arm._lock:
                arm.blocks.append(dict(arm.held, **dict(zip("xy", where(arm.held)))))
            arm.held, arm.gripper = None, "open"
            arm._move("start", phase, "retreat")
            return None
        return place(xy, phase)
    arm.place = place_
    return done


def test_a_block_that_slipped_back_frees_its_slot_and_is_delivered_again():
    """12/04 drill: the yellow slipped out at the lift and lay where it was taken; its place was not verified, its slot
    stayed taken, and with P1-P4 full the arm held the next yellow until someone took it off the gripper."""
    arm = FakeArm(FINALS, seconds=0.01)
    _place_once_elsewhere(arm, "yellow", lambda b: (b["x"] + 0.004, b["y"] - 0.002))
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1, "blue": 2, "yellow": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    ex = s.task.ex
    assert "not_delivered" in kinds(s) and not any(e["kind"] == "question" for e in ex.events)
    snap = ex.ledger.snapshot()
    assert snap["delivered"] == {"red": 1, "blue": 2, "yellow": 1} and snap["uncertain"] == {}
    places = [tuple(e["xy"]) for e in ex.events if e["kind"] == "skill_start" and e["skill"] == "place"]
    assert len(places) == 5 and len(set(places)) == 4          # the yellow's slot was used again


def _plush_arm():
    from agentic_sim.real_task.arm import FAKE_PLUSH_AT
    return FakeArm([{"color": "red", "x": 0.22, "y": 0.15},
                    {"color": "plush", "x": FAKE_PLUSH_AT[0], "y": FAKE_PLUSH_AT[1], "yaw": 0.4}], seconds=0.01)


def test_a_plush_the_landing_check_missed_counts_when_the_next_look_sees_it():
    """12/04 chat: the plush in the beige tray was not seen by its landing check; the order said it was still missing."""
    arm = _plush_arm()
    scan, hidden = arm.scan, []

    def scan_():                    # the landing check right after the plush's place misses it, later looks see it
        blocks, clear, reason = scan()
        if any(b["color"] == "plush" and b["y"] < 0 for b in blocks) and not hidden:
            hidden.append(1)
            blocks = [b for b in blocks if b["color"] != "plush"]
        return blocks, clear, reason
    arm.scan = scan_
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"plush": 1, "red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    ex = s.task.ex
    assert "late_verified" in kinds(s) and not any(e["kind"] == "question" for e in ex.events)
    assert ex.ledger.snapshot()["delivered"] == {"plush": 1, "red": 1} and ex.ledger.snapshot()["uncertain"] == {}
    assert sum(e["kind"] == "skill_start" and e["skill"] == "pick" for e in ex.events) == 2


def test_a_plush_that_fell_out_of_the_beige_tray_is_taken_again():
    """12/04 chat: released at P0 the plush went over the rim onto the table; it is the only one, so seen outside the
    beige tray it was never delivered and is picked again."""
    arm = _plush_arm()
    _place_once_elsewhere(arm, "plush", lambda b: (0.19, -0.28))      # on the table past the beige rim
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"plush": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    ex = s.task.ex
    assert "not_delivered" in kinds(s)
    assert ex.ledger.snapshot()["delivered"] == {"plush": 1} and ex.ledger.snapshot()["uncertain"] == {}


def test_a_delivered_block_taken_from_the_beige_tray_shows_in_the_order_and_is_sent_again():
    """12/04: blocks taken from the trays on the sly must show in the order at once. With the order done the arm keeps
    looking from park; a delivered block gone from the beige tray in two looks is taken off and delivered again (into
    the slot it left), quietly: no progress line for the idle looks and one task_done per finish."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1, "blue": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    ex = s.task.ex
    t0 = len(ex.events)
    assert arm.remove("red", tray="beige")
    arm.add("red", (0.24, 0.20))                        # put back into the pink tray
    assert run_until(s, lambda: any(e["kind"] == "delivered_removed" for e in ex.events[t0:]), timeout=30)
    assert run_until(s, lambda: ex.state == "done" and ex.ledger.delivered.get("red") == 1, timeout=30)
    words = Words(load(ROOT / "configs/chat.yaml")["colors"])
    gone = next(e for e in ex.events[t0:] if e["kind"] == "delivered_removed")
    assert gone["color"] == "red" and "被拿走" in words.event(gone) and "補送" in words.event(gone)
    watch = [e for e in ex.events if e["kind"] == "skill_start" and e.get("purpose") == "watch"]
    assert watch and all(words.progress(e) is None for e in watch)
    assert sum(e["kind"] == "task_done" for e in ex.events) == 2
    red = [e["xy"] for e in ex.events if e["kind"] == "skill_start" and e["skill"] == "place" and e["color"] == "red"]
    assert len(red) == 2 and red[1] == red[0]           # the red goes back into the slot it was taken from
    assert len([b for b in arm.blocks if b["color"] == "red" and b["y"] < 0]) == 1


def test_blocks_already_in_the_beige_tray_count_toward_the_first_order():
    """12/11 lab: after 重新開始 a blue and a red were still in the beige tray; 「one blue one red one dog」 sent another
    blue and then asked for a red. What the last look saw there counts as wanted and delivered: a total needs only the
    rest, an addition comes on top of it, and the chat says so."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    from agentic_sim.real_task.arm import FAKE_PLUSH_AT
    table = FINALS + [{"color": "plush", "x": FAKE_PLUSH_AT[0], "y": FAKE_PLUSH_AT[1], "yaw": 0.4}]
    arm = FakeArm(table, seconds=0.01)
    arm.add("blue", arm.slots[0])
    arm.add("red", arm.slots[1])
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_scan()                                         # the chat looks when it opens and on 重新開始
    h.cmd_task_order(counts={"blue": 1, "red": 1, "plush": 1}, mode="total")
    ex = s.task.ex
    assert run_until(s, lambda: ex.state == "done", timeout=30)
    picked = [e["color"] for e in ex.events if e["kind"] == "skill_start" and e["skill"] == "pick"]
    assert picked == ["plush"] and ex.question is None
    words = Words(load(ROOT / "configs/chat.yaml")["colors"])
    base = next(e for e in h.cmd_task_events()["events"] if e["kind"] == "baseline")
    assert "米盤上原本就有" in words.event(base) and "藍色 1" in words.event(base)

    arm = FakeArm(FINALS, seconds=0.01)                  # 「再一顆藍色」 on top of the blue already there
    arm.add("blue", arm.slots[0])
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_scan()
    h.cmd_task_order(counts={"blue": 1}, mode="add")
    assert run_until(s, lambda: s.task.ex.state == "done", timeout=30)
    assert s.task.ex.ledger.delivered == {"blue": 2}
    assert len([b for b in arm.blocks if b["color"] == "blue" and b["y"] < 0]) == 2


def test_a_delivered_block_taken_away_with_none_left_asks_the_shortage_question():
    arm = FakeArm([{"color": "red", "x": 0.22, "y": 0.15}], seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    assert arm.remove("red", tray="beige")
    assert run_until(s, lambda: s.task.ex.question is not None, timeout=30)
    q = s.task.ex.question
    assert q["kind"] == "shortage" and q["missing"] == {"red": 1}


def test_a_block_hidden_by_the_plush_in_the_beige_tray_is_not_taken_for_gone():
    arm = FakeArm([{"color": "red", "x": 0.22, "y": 0.15}], seconds=0.01)
    scan = arm.scan

    def plush_over_red():               # once the red is in the beige tray the plush stands there and hides it
        blocks, clear, reason = scan()
        red = [b for b in blocks if b["color"] == "red" and b["y"] < 0]
        if red and arm.where == "park":
            blocks = [b for b in blocks if b not in red] + [
                {"color": "plush", "tray": "beige", "x": red[0]["x"] + 0.03, "y": red[0]["y"] - 0.03, "z_top": 0.09,
                 "yaw": 0.0}]
        return blocks, clear, reason
    arm.scan = plush_over_red
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    ex = s.task.ex
    assert run_until(s, lambda: sum(e.get("purpose") == "watch" for e in ex.events if e["kind"] == "skill_start") >= 3,
                     timeout=30)
    assert "delivered_removed" not in kinds(s) and ex.ledger.delivered == {"red": 1}


def test_an_order_or_a_look_during_an_idle_watch_look_goes_on_normally():
    arm = FakeArm(FINALS, seconds=0.05)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.state == "done")
    ex = s.task.ex
    assert run_until(s, lambda: ex.skill is not None and ex.skill.params.get("purpose") == "watch", timeout=30)
    ex.look_now()                                       # 看一下桌面 while the watch look is on: no error
    h.cmd_task_order(counts={"blue": 1}, mode="add")
    assert run_until(s, lambda: ex.state == "done" and ex.ledger.delivered == {"red": 1, "blue": 1}, timeout=30)


def test_something_staying_over_a_tray_is_asked_about_and_the_arm_goes_on():
    """12/04 evening: the plush at the beige tray's edge was not recognised and read as a hand over the tray; the arm
    looked again every second for good. The same spot unclear four times asks the operator: moved away, the question
    goes by itself; "not a hand" (cleared) and the looks see past that spot."""
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    for answer in (True, False):
        arm = FakeArm([{"color": "red", "x": 0.22, "y": 0.15}], seconds=0.01)
        arm.over = {"tray": "beige", "xy": [0.192, -0.226], "height_mm": 73}
        s = RealSession(arm, log=lambda *a: None)
        h = RealHandler(s, fake=True)
        h.cmd_task_order(counts={"red": 1}, mode="total")
        ex = s.task.ex
        assert run_until(s, lambda: ex.question is not None, timeout=60)
        q = ex.question
        assert q["kind"] == "occluded" and q["options"] == ["cleared"]
        assert "不是手，繼續" in Words(load(ROOT / "configs/chat.yaml")["colors"]).question(q)
        if answer:
            h.cmd_task_answer(id=q["id"], choice="cleared")
        else:
            arm.over = None                             # moved away
        assert run_until(s, lambda: ex.state == "done" and ex.ledger.delivered == {"red": 1}, timeout=60)
        assert ("question_dropped" in kinds(s)) != answer


def test_a_delivered_plush_a_look_misses_now_and_then_is_not_taken_for_gone():
    """12/04 evening: one look missed the plush in the beige tray (its last frame only), the next matched; two park
    looks without it in a row made it "taken away" and the order wanted it again. Counted per colour, a look that
    misses it every other time never removes it."""
    from agentic_sim.real_task.arm import FAKE_PLUSH_AT
    arm = FakeArm([{"color": "plush", "x": FAKE_PLUSH_AT[0], "y": FAKE_PLUSH_AT[1], "yaw": 0.4}], seconds=0.01)
    scan, n = arm.scan, [0]

    def flaky():
        blocks, clear, reason = scan()
        if arm.where == "park" and any(b["color"] == "plush" and b["y"] < 0 for b in blocks):
            n[0] += 1
            if n[0] % 2:
                blocks = [b for b in blocks if b["color"] != "plush"]
        return blocks, clear, reason
    arm.scan = flaky
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"plush": 1}, mode="total")
    ex = s.task.ex
    assert run_until(s, lambda: ex.state == "done")
    assert run_until(s, lambda: n[0] >= 6, timeout=60)
    assert "delivered_removed" not in kinds(s) and ex.ledger.delivered == {"plush": 1}


def test_a_reset_is_not_refused_while_only_a_look_runs():
    import pytest
    """12/08 finals venue: waiting for a restock the executor looks every few seconds, 重新開始 was refused for 10 min."""
    from types import SimpleNamespace
    from agentic_sim.real_task.session import RealSession
    s = RealSession.__new__(RealSession)
    s.jog = SimpleNamespace(active=False)
    closed = []
    s.task = SimpleNamespace(ex=SimpleNamespace(skill=SimpleNamespace(name="observe"), close=lambda: closed.append(1)))
    s.stop_task()
    assert s.task is None and closed == [1]
    s.task = SimpleNamespace(ex=SimpleNamespace(skill=SimpleNamespace(name="pick"), close=lambda: None))
    with pytest.raises(RuntimeError):
        s.stop_task()


def _extra_red_taken_back(monkeypatch, arm):
    """An order for one red, then one blue instead (REAL_NO_RETURN=0): the red is extra and goes back."""
    monkeypatch.setenv("REAL_NO_RETURN", "0")
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"red": 1}, mode="total")
    ex = s.task.ex
    assert run_until(s, lambda: ex.ledger.delivered.get("red") == 1)
    ex.return_xy = lambda b: [0.40, 0.22]          # a free pink spot (the real arm picks one from the camera)
    h.cmd_task_order(counts={"blue": 1}, mode="total")
    assert run_until(s, lambda: ex.state == "done")
    retrieves = [e for e in ex.events if e["kind"] == "skill_start" and e["skill"] == "pick"
                 and e.get("purpose") == "retrieve"]
    return s, h, ex, retrieves


def test_a_retrieve_that_misses_twice_gives_up_instead_of_gripping_on():
    """12/08 finals venue: the retrieve kept gripping at the red's old beige spot past block_skipped."""
    import pytest
    from agentic_sim.chat.zh import Words
    from agentic_sim.config import load
    mp = pytest.MonkeyPatch()
    try:
        s, h, ex, retrieves = _extra_red_taken_back(mp, FakeArm(FINALS, seconds=0.01))   # the fake picks pink only
    finally:
        mp.undo()
    assert len(retrieves) == 2 and kinds(s).count("retrieve_given_up") == 1
    assert ex.ledger.delivered == {"red": 1, "blue": 1} and "block_skipped" not in kinds(s)
    words = Words(load(ROOT / "configs/chat.yaml")["colors"])
    line = words.event(next(e for e in h.cmd_task_events()["events"] if e["kind"] == "retrieve_given_up"))
    assert "拿走" in line and "粉盤" not in line


def test_a_return_not_seen_in_the_pink_tray_is_not_picked_again_from_the_beige():
    """12/08 15:48: the red went back to the pink tray, the look did not see it there, and the executor took it for
    still in the beige tray: missed, missed, ... at the old spot."""
    import pytest

    class Arm(FakeArm):
        def pick(self, block, phase=None):     # the real arm takes it from the beige tray too
            with self._lock:
                there = [b for b in self.blocks if self._tray(b) == "beige" and b["color"] == block["color"]]
                if there:
                    self.blocks.remove(there[0])
            if not there:
                return super().pick(block, phase)
            self._move("grasp", phase, "descend")
            self.held, self.gripper = there[0], "closed"
            self._move("lift", phase, "lift")
            return True, {"gripper_pct": 17.0}

        def place(self, xy, phase=None):       # back in the pink tray, the look does not see it
            if xy[1] > 0:
                self.held, self.gripper = None, "open"
                self._move("start", phase, "retreat")
                return None
            return super().place(xy, phase)

    mp = pytest.MonkeyPatch()
    try:
        s, h, ex, retrieves = _extra_red_taken_back(mp, Arm(FINALS, seconds=0.01))
    finally:
        mp.undo()
    assert len(retrieves) == 1
    assert [e.get("reason") for e in ex.events if e["kind"] == "retrieve_given_up"] == ["not_verified"]


def test_a_substitute_colour_takes_the_place_of_the_blocks_not_of_the_plush():
    """12/08 finals venue: blue and the plush short, 「換成黃色」 asked for yellow 2 and dropped the plush."""
    arm = FakeArm(FINALS, seconds=0.01)
    s = RealSession(arm, log=lambda *a: None)
    h = RealHandler(s, fake=True)
    h.cmd_task_order(counts={"blue": 3, "plush": 1}, mode="total")
    assert run_until(s, lambda: s.task.ex.question is not None)
    q = h.cmd_task_state()["question"]
    assert q["missing"] == {"blue": 1, "plush": 1} and "plush" not in q["substitute_candidates"]
    h.cmd_task_answer(id=q["id"], choice="substitute", color="yellow")
    assert run_until(s, lambda: s.task.ex.ledger.delivered.get("yellow") == 1)
    assert s.task.ex.ledger.target == {"blue": 2, "yellow": 1, "plush": 1}
