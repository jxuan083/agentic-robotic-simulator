#!/usr/bin/env python3
"""Coarse block positions (tray-local mm) from the global D455, or from a saved colour frame.

  python tools/real_locate.py --serial 038122250316 --out outputs/261125-camera/locate-1910
  python tools/real_locate.py --image outputs/<session>/episodes/<id>/global/<frame>.png --out <dir>

Writes rgb.png (live capture only), blocks.json and annotated.png (tray outline, origin dot, x,y mm and yaw).
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from agentic_sim.real_locate import draw, locate, reference_quads  # noqa: E402


def capture(serial, width=640, height=480, fps=30, warmup=30):
    import pyrealsense2 as rs

    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline = rs.pipeline()
    active = pipeline.start(cfg)
    try:
        from agentic_sim.real_hardware import fix_white_balance
        fix_white_balance(active)   # D455_WB / D455_EXPOSURE, as every other D455 opener
        for _ in range(warmup):  # let auto exposure settle
            pipeline.wait_for_frames(2000)
        return np.asanyarray(pipeline.wait_for_frames(2000).get_color_frame().get_data()).copy()
    finally:
        pipeline.stop()


def print_sizes(quads, pose):
    """Tray sizes (mm) at the rim plane from the fitted D455 pose, against the registered outer sizes."""
    from agentic_sim.real_locate import TRAYS
    from agentic_sim.real_place import camera_from_pose
    cam = camera_from_pose(str(pose))
    for tray, q in quads.items():
        c = cam.on_plane(np.asarray(q, float), 0.023)[:, :2] * 1000
        side = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
        lx, ly = TRAYS[tray]["outer_mm"]
        print(f"{tray}: {side[0]:.0f}/{side[2]:.0f} x {side[1]:.0f}/{side[3]:.0f} mm (registered {lx:.0f} x {ly:.0f}); "
              f"off by up to {max(abs(side[0] - lx), abs(side[2] - lx), abs(side[1] - ly), abs(side[3] - ly)):.0f} mm")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serial")
    source.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trays", type=Path, help="fixed tray corners JSON to use instead of detecting the trays")
    parser.add_argument("--save-trays", action="store_true",
                        help="the frame is a clean reference: save its tray corners as --out/trays.json")
    parser.add_argument("--outer", action="store_true", help="with --save-trays: corners on the trays' outer rim")
    parser.add_argument("--pose", type=Path, help="with --save-trays: D455 pose JSON, to print the tray sizes in mm")
    args = parser.parse_args(argv)
    # an empty folder is what a failed run left (e.g. a tray on the image border): reuse it, never overwrite a result
    args.out.mkdir(parents=True, exist_ok=args.out.is_dir() and not any(args.out.iterdir()))
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            raise SystemExit(f"cannot read {args.image}")
    else:
        image = capture(args.serial)
        cv2.imwrite(str(args.out / "rgb.png"), image)
    if args.save_trays:
        quads = reference_quads(image, outer=args.outer)
        trays = {"quads": quads,
                 "reference": str(args.image) if args.image else str(args.out / "rgb.png"),
                 "saved_unix": time.time(), "method": "outer rim" if args.outer else "colour frame"}
        if args.pose:
            print_sizes(quads, args.pose)
        (args.out / "trays.json").write_text(json.dumps(trays, indent=2) + "\n", encoding="utf-8")
        print(f"saved fixed tray corners {args.out / 'trays.json'}")
    if not args.save_trays:
        quads = json.loads(args.trays.read_text(encoding="utf-8"))["quads"] if args.trays else None
    result = locate(image, quads)
    result |= {"source": str(args.image) if args.image else f"D455 {args.serial} live", "captured_unix": time.time()}
    (args.out / "blocks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cv2.imwrite(str(args.out / "annotated.png"), draw(image, result))
    for warning in result["warnings"]:
        print("WARNING:", warning)
    for b in result["blocks"]:
        print(f"{b['tray']:5s} {b['color']:6s} x {b['x_mm']:6.1f} mm  y {b['y_mm']:6.1f} mm  yaw {b['yaw_deg']:4.0f} deg"
              + ("  (tray clipped)" if b["tray_clipped"] else ""))
    print(f"saved {args.out}/blocks.json and annotated.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
