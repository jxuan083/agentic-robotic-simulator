"""Grasp trials and the success map (agentic_sim.grasp_trials, tools/grasp_map.py; docs/grasp-refine.md)."""

import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from agentic_sim import grasp_trials as T  # noqa: E402


def test_trials_are_counted_per_cell_and_version_and_drawn(tmp_path):
    log = tmp_path / "trials.jsonl"
    for v, x, y, ok in [("v1", 0.21, 0.11, False), ("v1", 0.215, 0.115, True), ("v1", 0.25, 0.11, True),
                        ("v2", 0.21, 0.11, True), ("v2", 0.212, 0.118, True)]:
        T.record({"object": "block", "x": x, "y": y, "success": ok, "version": v}, log)
    T.record({"object": "plush", "x": 0.2, "y": 0.1, "success": False, "version": "p0"}, log)
    trials = T.load(log, "block")
    s = T.summarize(trials)
    assert list(s) == ["v1", "v2"] and (s["v1"]["success"], s["v1"]["trials"]) == (2, 3)
    assert s["v1"]["cells"][(5, 2)] == [1, 2] and s["v2"]["cells"][(5, 2)] == [2, 2]
    rows = {tuple(r["cell"]): r for r in T.table(s)}
    assert rows[(6, 2)]["v2"] == [0, 0] and rows[(5, 2)]["x_mm"] == 220
    pink = np.array([[0.16, 0.05], [0.40, 0.05], [0.40, 0.25], [0.16, 0.25]])
    T.draw(trials, tmp_path / "map.png", trays={"pink": pink})
    assert (tmp_path / "map.png").stat().st_size > 1000


def test_grid_cells_keep_clear_of_the_rim_and_inside_the_zone():
    from grasp_map import grid_cells
    pink = np.array([[0.16, 0.05], [0.40, 0.05], [0.40, 0.25], [0.16, 0.25]])
    zone = {"phi_deg": [-90, 90], "r_safe_m": [0.33, 0.33], "r_min_m": 0.12}
    cells = grid_cells(pink, zone, 0.04, 0.025)
    assert cells and all(0.185 <= (i + 0.5) * 0.04 <= 0.375 and 0.075 <= (j + 0.5) * 0.04 <= 0.225 for i, j in cells)
    assert all(np.hypot((i + 0.5) * 0.04, (j + 0.5) * 0.04) <= 0.33 for i, j in cells)
    assert len(grid_cells(pink, zone, 0.04, 0.05)) < len(cells)       # the plush needs more room


def test_every_pick_is_logged_and_a_plush_on_its_side_is_taken_by_its_side_grasp(tmp_path):
    from real_task_server import RealArm

    arm = RealArm.__new__(RealArm)
    arm.args = Namespace(trial_label=None, trial_log=str(tmp_path / "t.jsonl"))
    arm.plush_method, arm.pan_xy, arm.where = "program", (0.023, 0.021), "park"
    arm._to_start, arm.rest = (lambda: None), (lambda **k: None)
    arm.placer = Namespace(set_grip=lambda *a: None)
    planned = []
    arm.eps = Namespace(grasp_plush=lambda plan: (planned.append(plan), (8.6, None))[1])   # closes empty
    arm.plushes = [{"color": "plush", "x": 0.21, "y": 0.13, "z_top": 0.06, "height_mm": 60.0, "yaw": 0.0,
                    "upright": False, "state": "side", "head": [0.21, 0.13],
                    "parts": {"dog": [0.20, 0.13], "tram": [0.22, 0.13]}}]
    arm._plush_on_table = lambda det: True                  # the D455 still sees it where it was: a miss
    ok, info = arm.pick({"color": "plush", "x": 0.212, "y": 0.131, "z_top": 0.06, "yaw": 0.0}, trial={"cell": [5, 3]})
    assert not ok and info["reason"] == "missed" and planned[0]["state"] == "side" and planned[0]["part"] == "tram"
    # 12/02: squeezed in the dog's neck it read 9.9 % (under held_pct 10) and was let go; now the D455 decides
    arm.eps = Namespace(grasp_plush=lambda plan: (9.9, None))
    arm._plush_on_table = lambda det: False
    ok, info = arm.pick({"color": "plush", "x": 0.212, "y": 0.131, "z_top": 0.06, "yaw": 0.0})
    assert ok and info["held_by"] == "d455" and info["gripper_pct"] == 9.9
    # 12/04: closed on nothing (8.3 %) is a miss even when the D455 no longer sees the toy on the table
    arm.eps = Namespace(grasp_plush=lambda plan: (8.3, None))
    ok, info = arm.pick({"color": "plush", "x": 0.212, "y": 0.131, "z_top": 0.06, "yaw": 0.0})
    assert not ok and "held_by" not in info
    arm._pick_block = lambda block, phase: (True, {"gripper_pct": 16.5, "outward_mm": 10.0})
    assert arm.pick({"color": "red", "x": 0.25, "y": 0.1, "z_top": 0.03, "yaw": 0.2})[0]
    rows = T.load(tmp_path / "t.jsonl")
    assert [(r["object"], r["success"], r["reason"]) for r in rows] == [
        ("plush", False, "missed"), ("plush", True, ""), ("plush", False, "missed"), ("block", True, "")]
    assert rows[0]["plan"]["state"] == "side" and rows[0]["cell"] == [5, 3] and rows[0]["source"] == "task-server"
    # what the D455 saw goes with it, so the miss can be replayed in simulation (the grasp-refine skill)
    assert rows[0]["seen"]["state"] == "side" and rows[0]["seen"]["parts"]["tram"] == [0.22, 0.13]
    assert rows[1]["held_by"] == "d455"
    assert rows[3]["version"] == "s1" and rows[3]["outward_mm"] == 10.0


def test_a_plush_demonstration_is_read_in_the_plan_parameters(tmp_path):
    """demos: the commanded grasp centre at the close, relative to the detected head, in grasp_plan's parameters;
    a demonstration that closed exactly where the plan would reads the plan's own parameters back."""
    import json
    import math
    from grasp_map import demo_offsets
    from agentic_sim.real_kinematics import ARM, ArmModel
    from agentic_sim.real_place import make_corr
    from agentic_sim.real_plush import grasp_params, grasp_plan
    from agentic_sim.real_route_fake import CHANNEL

    calib = {j: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 1047, "range_max": 3047}
             for i, j in enumerate((*ARM, "gripper"))}
    m = ArmModel(calib, ROOT)
    cmd = dict(CHANNEL) | {"gripper": 10.0}
    ee = m.ee(cmd)
    p = {k: v for k, v in grasp_params().items() if k != "states"} | {"radial_mm": 3.0, "tangential_mm": -2.0}
    pan = tuple(m.pan_origin[:2])
    # the head that this close point is the plan for: solve by fixed point (the radial direction depends on the head)
    head = ee[:2].copy()
    for _ in range(20):
        plan = grasp_plan({"x": 0, "y": 0, "z_top": ee[2] + p["below_top_mm"] / 1000, "head": head.tolist()}, pan, p)
        head = head + (ee[:2] - np.array(plan["xyz"][:2]))
    ep = tmp_path / "episodes" / "P0001"
    ep.mkdir(parents=True)
    (ep / "review.json").write_text(json.dumps({"frames": {"close": {"frame": 1}, "lift": {"frame": 2}},
                                                "target": {"d455": {"object": "plush", "color": "plush",
                                                                    "x_mm": 0, "y_mm": 0, "yaw_deg": 30.0,
                                                                    "head_mm": (head * 1000).tolist(),
                                                                    "height_mm": (ee[2] * 1000 + p["below_top_mm"]),
                                                                    "upright": True}}}))
    rows = [dict(CHANNEL) | {"gripper": 55.0}, cmd, cmd]
    (ep / "control.jsonl").write_text("\n".join(json.dumps({"arms": {"right": {"command": c,
                                                                              "readback": c | {"gripper": 22.0}}}})
                                                for c in rows))
    out = demo_offsets(ep, m, make_corr("0,0,0"), None, pan)
    assert math.isclose(out["radial_mm"], 3.0, abs_tol=0.15) and math.isclose(out["tangential_mm"], -2.0, abs_tol=0.15)
    assert math.isclose(out["below_top_mm"], p["below_top_mm"], abs_tol=0.15)
    assert out["open_pct"] == 55.0 and out["held_pct"] == 22.0


def test_the_carrying_grasp_is_the_last_closure_before_the_carry_not_a_first_try():
    """12/01 plush demonstrations: closed, lifted, set down, opened and closed again before carrying it away."""
    import types
    from grasp_map import carry_marks

    # (gripper %, grasp centre height mm) per frame: down, close (1st), lift 6 cm, down, open, close (2nd), carry, place
    trace = ([(39, 200)] * 5 + [(39, z) for z in range(200, 60, -20)] + [(g, 60) for g in (33, 26, 20, 15, 10)]
             + [(10, z) for z in range(60, 125, 15)] + [(10, z) for z in range(120, 45, -15)] + [(36, 45)] * 3
             + [(g, 45) for g in (32, 28, 25, 23)] + [(23, z) for z in range(45, 130, 10)] + [(23, 130)] * 12
             + [(23, z) for z in range(130, 60, -20)] + [(39, 60)] * 5)
    rows = [{"arms": {"right": {"readback": {"gripper": g, "z": z}}}} for g, z in trace]
    model = types.SimpleNamespace(ee=lambda j: np.array([0.0, 0.0, j["z"] / 1000]))
    m = carry_marks(rows, model)
    second = next(i for i, (g, z) in enumerate(trace) if g == 32)
    assert m["close"] == second - 1 and trace[m["lift"]] == (23, 130) and m["held_pct"] == 23.0
