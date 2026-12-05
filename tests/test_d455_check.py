"""rig-setup recognition check: block matching, plush state, site palette."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import d455_check as C  # noqa: E402
from agentic_sim import real_d455 as D  # noqa: E402


def _block(color, hsv, y):
    return {"color": color, "hsv": hsv, "x": 0.3, "y": y, "height_mm": 30.0, "tray": "pink"}


def test_blocks_match_left_to_right_and_flag_a_wrong_colour():
    blocks = [_block("blue", list(D.COLOR_REF["blue"]), 0.05), _block("red", list(D.COLOR_REF["red"]), 0.15)]
    r = C.check_blocks(blocks, ["red", "blue"])
    assert r["ok"] and [x["read"] for x in r["rows"]] == ["red", "blue"]
    r = C.check_blocks(blocks, ["red", "yellow"])
    assert not r["ok"] and not r["rows"][1]["ok"]


def test_extra_blocks_fail_the_count_and_are_listed():
    blocks = [_block("red", list(D.COLOR_REF["red"]), 0.15), _block("blue", list(D.COLOR_REF["blue"]), 0.05)]
    r = C.check_blocks(blocks, ["red"])
    assert not r["ok"] and r["count"] == [2, 1] and r["extra"][0]["read"] == "blue"


def test_plush_state_is_checked():
    assert C.check_plush([{"state": "tilted", "height_mm": 85.0}], "tilted")["ok"]
    assert not C.check_plush([{"state": "sitting", "height_mm": 95.0}], "tilted")["ok"]
    assert not C.check_plush([], "side")["ok"]
    assert C.check_plush([], None) is None


def test_fitted_palette_uses_matched_frames_and_wraps_red_hue():
    rows = [{"want": "red", "hsv": [178, 200, 190]}, {"want": "red", "hsv": [2, 210, 200]}]
    res = [{"blocks": {"count": [1, 1], "rows": rows[:1]}}, {"blocks": {"count": [1, 1], "rows": rows[1:]}},
           {"blocks": {"count": [2, 1], "rows": [{"want": "red", "hsv": [90, 90, 90]}]}}]
    pal = C.fit_palette(res, ["red"])
    assert set(pal) == {"red"} and (pal["red"][0] < 3 or pal["red"][0] > 177) and pal["red"][1] == 205.0


def test_site_palette_overrides_the_reference_colours(tmp_path):
    saved = dict(D.COLOR_REF)
    try:
        p = tmp_path / "palette.json"
        p.write_text(json.dumps({"palette": {"yellow": [30, 150, 180], "not_a_colour": [0, 0, 0]}}))
        D.apply_palette(p)
        assert D.COLOR_REF["yellow"] == (30.0, 150.0, 180.0) and "not_a_colour" not in D.COLOR_REF
        assert D.classify((30, 150, 180))[0] == "yellow"
    finally:
        D.COLOR_REF.clear()
        D.COLOR_REF.update(saved)
