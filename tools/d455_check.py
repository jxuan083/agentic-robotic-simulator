#!/usr/bin/env python3
"""rig-setup recognition check: does the D455 read this site's blocks and plush right (light, table colour)?

The operator lays out known blocks (and the plush in a known resting state), saves frames from the preview
(`tools/lab_day.sh d455`, key s: outputs/d455/locate-*.npz), and names what is there:

  tools/lab_day.sh d455-check outputs/d455/locate-1012*.npz --expect red blue yellow purple --plush tilted
  tools/lab_day.sh d455-check <frames> --expect ... --fit-palette outputs/<date>-palette.json

--expect lists the block colours in order from the arm's left to its right (+Y first), as the arm sees the table.
Per frame and block: the colour read, its distance to the expected colour, the margin to the next-nearest colour;
the plush state and height against the thresholds. --fit-palette writes this site's measured block colours (median
HSV per expected colour over the frames whose block count matched) as a palette for D455_PALETTE, and re-reads the
frames with it. Exit code 0 when every frame passes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from agentic_sim import real_d455 as D  # noqa: E402
from agentic_sim import real_plush as RP  # noqa: E402

MAX_DIST = 0.45       # typical 0.1-0.25 when the light suits the palette; 0.4+ is a white balance / palette problem
MIN_MARGIN = 0.15     # nearest vs next-nearest colour: below this one lamp change flips the colour


def distances(hsv) -> dict:
    """Distance of a measured HSV to every palette colour (the classify metric)."""
    h, s, v = (float(x) for x in hsv)
    out = {}
    for name, (rh, rs, rv) in D.COLOR_REF.items():
        dh = min(abs(h - rh), 180 - abs(h - rh)) / 12.0
        out[name] = math.sqrt((dh * min(1.0, s / 90.0)) ** 2 + ((s - rs) / 90.0) ** 2 + ((v - rv) / 110.0) ** 2)
    return out


def check_blocks(blocks: list, expect: list) -> dict:
    """Blocks sorted from the arm's left (+Y) to its right, matched to the expected colours in that order."""
    seen = sorted(blocks, key=lambda b: -b["y"])
    rows, ok = [], len(seen) == len(expect)
    extra = [{"read": b["color"], "xy_mm": [round(b["x"] * 1000), round(b["y"] * 1000)], "tray": b.get("tray")}
             for b in seen[len(expect):]]
    for b, want in zip(seen, expect):
        d = distances(b["hsv"])
        others = sorted(v for k, v in d.items() if k != want)
        row = {"want": want, "read": b["color"], "dist": round(d.get(want, 9.0), 2),
               "margin": round(others[0] - d.get(want, 9.0), 2) if others else 9.0, "hsv": b["hsv"],
               "xy_mm": [round(b["x"] * 1000), round(b["y"] * 1000)], "height_mm": b["height_mm"]}
        row["ok"] = row["read"] == want and row["dist"] <= MAX_DIST and row["margin"] >= MIN_MARGIN
        ok &= row["ok"]
        rows.append(row)
    return {"ok": ok, "count": [len(seen), len(expect)], "rows": rows, "extra": extra}


def check_plush(plushes: list, want: str | None) -> dict | None:
    if not want:
        return None
    if len(plushes) != 1:
        return {"ok": False, "want": want, "read": None, "why": f"{len(plushes)} plush(es) found"}
    p = plushes[0]
    return {"ok": p["state"] == want, "want": want, "read": p["state"], "height_mm": p["height_mm"],
            "rule": f"side < {RP.SIDE_MAX_MM:.0f} mm <= tilted < {RP.SITTING_MIN_MM:.0f} mm <= sitting (if the top is"
                    f" >= {RP.TAN_TOP:.0%} tan)"}


def circ_median_hue(h: list) -> float:
    a = np.radians(np.asarray(h, float) * 2.0)            # OpenCV hue 0-180 -> full circle
    m = math.degrees(math.atan2(np.median(np.sin(a)), np.median(np.cos(a)))) / 2.0
    return m % 180.0


def fit_palette(results: list, expect: list) -> dict:
    """Median HSV of each expected colour over the frames whose block count matched."""
    got = {}
    for r in results:
        if r["blocks"]["count"][0] != r["blocks"]["count"][1]:
            continue
        for row in r["blocks"]["rows"]:
            got.setdefault(row["want"], []).append(row["hsv"])
    pal = {}
    for name, hs in got.items():
        hs = np.asarray(hs, float)
        pal[name] = [round(circ_median_hue(hs[:, 0]), 1), round(float(np.median(hs[:, 1])), 1),
                     round(float(np.median(hs[:, 2])), 1)]
    return pal


def read_frame(path: Path, cam, quads) -> dict:
    z = np.load(path)
    blocks, plushes, rejected, info = RP.scene(z["bgr"], z["depth"], cam, quads)
    return {"frame": path.name, "blocks_raw": blocks, "plushes": plushes, "rejected": rejected,
            "occluded": info.get("occluded")}


def report(results: list, expect: list) -> bool:
    all_ok = True
    for r in results:
        b, p = r["blocks"], r["plush"]
        ok = b["ok"] and (p is None or p["ok"]) and not r.get("occluded")
        all_ok &= ok
        print(f"\n{r['frame']}: {'通過' if ok else '不通過'}  方塊 {b['count'][0]}/{b['count'][1]}"
              + ("  ！托盤上方有東西擋住" if r.get("occluded") else ""))
        for row in b["rows"]:
            flag = "OK" if row["ok"] else "!!"
            print(f"  {flag} 應為 {row['want']:11s} 讀成 {row['read']:11s} 色距 {row['dist']:.2f}  與次近色差 "
                  f"{row['margin']:+.2f}  HSV {row['hsv']}  位置 {row['xy_mm']} mm  高 {row['height_mm']} mm")
        if b["count"][0] != b["count"][1]:
            print("  方塊數不對。多出來的：", b["extra"], "；被排除的：", [x.get("why") for x in r["rejected"]])
        if p is not None:
            print(f"  {'OK' if p['ok'] else '!!'} 玩偶 應為 {p['want']} 讀成 {p.get('read')}"
                  + (f"  高 {p['height_mm']} mm（{p['rule']}）" if p.get("height_mm") is not None else f"  {p.get('why')}"))
    return all_ok


def run(paths, cam, quads, expect, plush, tray=None):
    out = []
    for f in paths:
        r = read_frame(f, cam, quads)
        r["blocks"] = check_blocks([b for b in r["blocks_raw"] if not tray or b.get("tray") == tray], expect)
        r["plush"] = check_plush(r["plushes"], plush)
        out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="+", type=Path, help="saved preview frames (locate-*.npz)")
    ap.add_argument("--pose", required=True)
    ap.add_argument("--trays")
    ap.add_argument("--expect", nargs="*", default=[], choices=list(D.COLOR_REF), help="block colours, arm's left to right")
    ap.add_argument("--tray", choices=["pink", "beige"], help="only the blocks in this tray")
    ap.add_argument("--plush", choices=["sitting", "tilted", "side"], help="the plush's resting state, if it is there")
    ap.add_argument("--fit-palette", type=Path, help="write this site's measured block colours here (for D455_PALETTE)")
    ap.add_argument("--json", type=Path, help="write the full result here")
    a = ap.parse_args(argv)
    from agentic_sim.real_place import camera_from_pose
    cam = camera_from_pose(a.pose)
    quads = json.loads(Path(a.trays).read_text())["quads"] if a.trays and Path(a.trays).exists() else None
    results = run(a.frames, cam, quads, a.expect, a.plush, a.tray)
    ok = report(results, a.expect)
    if a.fit_palette:
        pal = fit_palette(results, a.expect)
        if not pal:
            print("\n沒有方塊數相符的畫面，無法量色。")
        else:
            a.fit_palette.parent.mkdir(parents=True, exist_ok=True)
            a.fit_palette.write_text(json.dumps({"palette": pal, "frames": [str(f) for f in a.frames]}, indent=1))
            print(f"\n這個場地量到的顏色 → {a.fit_palette}：{pal}")
            D.apply_palette(a.fit_palette)
            print("用新色表重讀：")
            ok = report(run(a.frames, cam, quads, a.expect, a.plush, a.tray), a.expect)
            print(f"\n要用它：export D455_PALETTE={a.fit_palette}，再 rig-save；之後每個工具都用這個色表。")
    if a.json:
        a.json.write_text(json.dumps([{k: v for k, v in r.items() if k != "blocks_raw"} for r in results],
                                     ensure_ascii=False, indent=1, default=float))
    print("\n全部通過" if ok else "\n有不通過的項目：照 rig-setup 的「辨識檢查」處理")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
