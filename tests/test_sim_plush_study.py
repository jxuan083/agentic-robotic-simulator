"""grasp-refine sim-vs-real check: real trials -> replay cases -> agreement (no physics here)."""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import sim_plush_study as ST  # noqa: E402

TRAY = {"c": np.array([0.292, 0.184]), "yaw": 0.0419, "half": np.array([0.1475, 0.11])}


def test_tilt_rear_falls_back_along_the_tram():
    for i in range(20):
        c = ST.sample_case(i, 7, TRAY, "tilt_rear")
        assert -130.0 <= c["start"]["y"] <= -110.0 and abs(c["start"]["x"]) <= 10.0
        assert 0.010 <= c["roll"] <= 0.025


def test_other_families_draw_the_same_cases_as_before():
    # adding tilt_rear must not shift the seeded cases of the earlier studies
    c = ST.sample_case(3, 261203, TRAY, "tilted")
    assert c["family"] == "tilted" and 95 <= abs(c["start"]["y"]) <= 130


def _trials(tmp_path):
    rows = [
        {"object": "plush", "version": "v", "time": "t1", "x": 0.23, "y": 0.15, "success": True, "gripper_pct": 19.0,
         "plan": {"state": "tilted"}},
        {"object": "plush", "version": "v", "time": "t2", "x": 0.25, "y": 0.0, "success": True, "gripper_pct": 8.7,
         "seen_state": "side"},
        {"object": "plush", "version": "other", "time": "t3", "x": 0.2, "y": 0.1, "success": True, "gripper_pct": 20},
        {"object": "block", "version": "v", "time": "t4", "x": 0.2, "y": 0.1, "success": True},
    ]
    p = tmp_path / "grasp_trials.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return ST.real_trials(p, ["v"])


def test_real_trials_keep_the_label_and_apply_the_held_rule(tmp_path):
    t = _trials(tmp_path)
    assert [(x["state"], x["real_ok"]) for x in t] == [("tilted", True), ("side", False)]


def test_replay_cases_sit_at_the_trial_spot_inside_the_sim_tray(tmp_path):
    t = _trials(tmp_path)
    cases = ST.replay_cases(t, 3, 1, TRAY)
    assert len(cases) == 6 and [c["trial"] for c in cases] == [0, 0, 0, 1, 1, 1]
    assert cases[0]["family"] == "tilt_rear" and cases[3]["family"] == "side"
    assert math.dist(cases[0]["spot"], t[0]["xy"]) < 1e-3          # inside the tray: unchanged
    c, s = math.cos(TRAY["yaw"]), math.sin(TRAY["yaw"])
    local = np.array([[c, s], [-s, c]]) @ (np.asarray(cases[3]["spot"]) - TRAY["c"])
    assert np.all(np.abs(local) <= TRAY["half"] - 0.045 + 1e-6)       # y = 0 lay outside: pulled in


def test_agreement_counts_the_sim_majority_against_the_real_outcome(tmp_path):
    t = _trials(tmp_path)
    rows = [{"case": {"trial": 0}, "trials": {"p2": {"success": s}}} for s in (True, True, False)]
    rows += [{"case": {"trial": 1}, "trials": {"p2": {"success": s}}} for s in (True, True, True)]
    rows += [{"case": {"trial": 1}, "trials": {}}]                     # not detected: no grasp to count
    out = ST.agreement(t, rows)
    assert out["tilted"] == {"real": [1, 1], "sim": [2, 3], "match": [1, 1]}
    assert out["side"] == {"real": [0, 1], "sim": [3, 3], "match": [0, 1]}
