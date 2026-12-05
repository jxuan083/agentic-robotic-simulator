#!/usr/bin/env python3
"""The plush program grasp over many rest poses with a D455-like sensor: every candidate grasp on the same case.

  export MENAGERIE_DIR=$PWD/outputs/mujoco_menagerie MUJOCO_GL=egl
  uv run --with opencv-python-headless tools/sim_plush_study.py run --cases 600 --out outputs/grasp_map/study-261203
  uv run --with opencv-python-headless tools/sim_plush_study.py report outputs/grasp_map/study-261203
  uv run --with opencv-python-headless tools/sim_plush_study.py real            # detector on the saved real frames

Why (12/02 real p2, 5/10): tools/sim_plush_states.py had 3 hand-picked poses, a clean rendered depth and an exact
arm. On the real D455 a tilted plush's top outline (the tram end, 60 x 50 mm) reads 52-60 x 48-56 mm, nearly square,
so its long axis (top_yaw) is a grid direction (0 / 90 deg on all 7 real tilted frames of 12/01) and the jaw turned
about 90 deg off on the 3 tilted misses; the clean render gave 60 x 50 and never showed it.

Per case (seeded, reproducible):
  pose     family sitting / side / tilted (head down, the tram leaning up, either end) / drop (any rotation), each
           with a continuous yaw and spread around the family; the spot anywhere in the reachable pink tray (walls
           included: the plush may come to rest against one).
  softness the fabric toy keeps the pose it is put down in (it does not roll off a corner like a rigid box):
           rolling friction on the plush (condim 6), plus random sliding friction and mass.
  sensor   depth: stereo smoothing (normalised Gaussian over valid pixels), depth-correlated noise growing with z^2,
           holes at depth edges, 1 mm steps; colour: per-channel gain and brightness.
  errors   the detection uses a camera pose off by ~0.3 deg / 3 mm (pose fit); the executed grasp is off by ~4 mm
           horizontally and 2 mm vertically (CORR residual, the same offset for every candidate of the case).
Then the settled scene is copied for every candidate grasp of the detected state (paired comparison) and each runs
open -> above -> down -> close -> lift -> 1 s hold. Success as tools/sim_plush_states.py: lift >= 45 mm, slip < 5 mm,
the moving jaw on the plush.

Ground truth state from the settled pose: sitting (body up), side (body y vertical), tilted (else; inverted when
the bottom faces up).

Sensor model check (`real` vs a clean render): the 12/01 real tilted plush (head down, the tram leaning ~30 deg
from vertical, its grey underside up) reads top 52-60 x 48-56 mm, footprint short side 60-64 mm; the same pose
rendered reads top 56-60 x 54-56 (a horizontal cut through the leaning 60 x 50 end is nearly square), so the near-square
top is the pose, not noise. Stereo smoothing above ~3 px widens the footprint past the real 64 mm.

Limits: rigid primitives with rolling friction stand in for a soft toy (no squeeze: the real one gives way under a
finger and reads 6-15 mm lower on the D455); the gripper opening table is the Menagerie model's; the sensor model is
fitted by eye to the 14 real frames of 12/01 (`real`), not a calibrated noise model.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

FAMILIES = (("sitting", 0.22), ("side", 0.30), ("tilted", 0.36), ("drop", 0.12))
# tilt_up (12/01-12/03 real: every real tilted pose; head down does not stay put): the dog up, the toy tipped back
# part way about the tram's long axis (the dog faces across the tram, +Y), face up, on the tram's back bottom edge;
# the soft toy stays there, the rigid model with more rolling friction. Rendered it matches the 12/03 frames (face
# and the window band seen from above, the grey underside towards the camera). Tipped along the tram instead (y) it
# stands on the tram's end, and past ~60 deg falls flat (a clear lean the p3 grasp handles). Only with --family (the
# cases of the earlier studies stay the same); the state is tilted below 70 deg (the real D455 reads 84-86 mm high);
# `report --tilt 30 75` keeps the part-way tilts.
# tilt_rear (12/05, set by the operator against the 12/04 side video of a real tilted grasp): the toy fallen back about
# 120 deg along the tram, the tram's tail and the dog's head on the tray (a triangle), the tram's number end up, the
# dog's face up. tilt_up above is NOT this pose: seen only from the D455 above, a roll about the tram axis looked alike.
# Rigid, it reads ~100 mm high (the soft real toy 84-91 mm); its state is tilted.
REAR_RANGE = (110.0, 130.0)     # tilt_rear start fall (deg, about y, negative = back); sideways lean +-10
TIP_RANGE = (30.0, 58.0)        # tilt_up start tip (deg) about the tram axis; --tip overrides
R_RANGE = (0.17, 0.31)          # plush centre from the base (the real safe zone reaches 0.27-0.32 m)


# ---------------------------------------------------------------- cases

def rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def tray_inner(scene_cfg) -> dict:
    from agentic_sim.config import v
    t = scene_cfg["trays"]["storage_pink"]
    (lx, ly), wall = v(t["outer_size"]), float(v(t["wall_thickness"]))
    return {"c": np.array(v(t["center_xy"]), float), "yaw": math.radians(float(v(t["yaw_deg"]))),
            "half": np.array([lx / 2 - wall, ly / 2 - wall])}


def sample_case(i: int, seed: int, tray: dict, family: str | None = None) -> dict:
    rng = np.random.default_rng([seed, i])
    names, w = zip(*FAMILIES)
    family = family or str(rng.choice(names, p=np.array(w) / sum(w)))
    yaw = float(rng.uniform(0, 360))
    if family == "tilt_up":
        # the dog faces +Y (across the tram): tipped back = about the tram's long axis X, face up
        start = {"z": yaw, "x": float(rng.uniform(*TIP_RANGE)), "y": rng.uniform(-10, 10)}
    elif family == "tilt_rear":
        start = {"z": yaw, "y": -float(rng.uniform(*REAR_RANGE)), "x": float(rng.uniform(-10, 10))}
    elif family == "sitting":
        start = {"z": yaw, "x": rng.uniform(-8, 8), "y": rng.uniform(-8, 8)}
    elif family == "side":
        start = {"z": yaw, "x": float(rng.choice([-1, 1])) * (90 + rng.uniform(-20, 20)), "y": rng.uniform(-15, 15)}
    elif family == "tilted":   # head down, the tram leaning up on one end (12/01 real: the grey underside shows)
        start = {"z": yaw, "y": float(rng.choice([-1, 1])) * rng.uniform(95, 130), "x": rng.uniform(-15, 15)}
    else:
        q = rng.normal(size=4)
        start = {"quat": (q / np.linalg.norm(q)).tolist()}
    c, s = math.cos(tray["yaw"]), math.sin(tray["yaw"])
    for _ in range(1000):
        u = rng.uniform(-1, 1, 2) * tray["half"]
        xy = tray["c"] + np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
        if R_RANGE[0] <= math.hypot(*xy) <= R_RANGE[1]:
            break
    roll = float(rng.uniform(0.004, 0.015))
    if family in ("tilt_up", "tilt_rear"):
        roll = float(rng.uniform(0.010, 0.025))
    return {"id": i, "seed": seed, "family": family, "start": start, "spot": [round(float(x), 4) for x in xy],
            "roll": roll, "friction": float(rng.uniform(0.7, 1.2)),
            "mass_scale": float(rng.uniform(0.85, 1.15)),
            "sensor": {"sigma_px": float(rng.uniform(1.5, 3.0)), "noise_mm": float(rng.uniform(1.0, 2.5)),
                       "hole": float(rng.uniform(0.1, 0.4)), "gain": rng.uniform(0.9, 1.1, 3).tolist(),
                       "bright": float(rng.uniform(0.85, 1.15))},
            "cam_err": {"rot_deg": rng.normal(0, 0.3, 3).tolist(), "t_mm": rng.normal(0, 3.0, 3).tolist()},
            "exec_err_mm": [float(rng.normal(0, 4.0)), float(rng.normal(0, 4.0)), float(rng.normal(0, 2.0))]}


def start_matrix(start: dict) -> np.ndarray:
    if "quat" in start:
        import mujoco
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, np.asarray(start["quat"], float))
        return m.reshape(3, 3)
    return rot("z", start["z"]) @ rot("y", start.get("y", 0.0)) @ rot("x", start.get("x", 0.0))


def true_state(R: np.ndarray) -> str:
    if R[2, 2] > 0.8:
        return "sitting"
    if abs(R[2, 1]) > 0.7:
        return "side"
    return "inverted" if R[2, 2] < -0.8 else "tilted"


# ---------------------------------------------------------------- sensor

def d455_depth(depth: np.ndarray, rng, sigma_px: float, noise_mm: float, hole: float) -> np.ndarray:
    import cv2
    valid = (depth > 0).astype(np.float32)
    d = cv2.GaussianBlur(depth * valid, (0, 0), sigma_px) / np.maximum(cv2.GaussianBlur(valid, (0, 0), sigma_px), 1e-6)
    n = cv2.GaussianBlur(rng.normal(0, 1, depth.shape).astype(np.float32), (0, 0), 1.5)
    d = d + n * (noise_mm / 1000 / max(float(n.std()), 1e-6)) * (d / 0.6) ** 2
    k = np.ones((5, 5), np.uint8)
    edge = (cv2.dilate(depth, k) - cv2.erode(depth, k)) > 0.015
    d[edge & (rng.random(depth.shape) < hole)] = 0
    d = np.round(d * 1000) / 1000
    d[valid == 0] = 0
    return d.astype(np.float32)


def d455_colour(bgr: np.ndarray, rng, gain, bright) -> np.ndarray:
    out = bgr.astype(np.float32) * np.asarray(gain, np.float32)[::-1] * bright + rng.normal(0, 3, bgr.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def off_camera(cam, err: dict):
    """The camera the detector believes in: the true pose turned / moved by the case's pose-fit error."""
    from agentic_sim.real_d455 import Camera
    a = err["rot_deg"]
    dR = rot("x", a[0]) @ rot("y", a[1]) @ rot("z", a[2])
    return Camera({"fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy}, dR @ cam.R,
                  cam.t + np.asarray(err["t_mm"]) / 1000)


# ---------------------------------------------------------------- candidates

# Parameter grids per (true) resting state. Each case runs p2 (configs/real_plush.json of 12/02) and K configurations
# drawn from its state's grid, so every value is tried across many poses (a fractional factorial over the cases).
GRIDS = {
    "tilted": {"lean_grip": ["across", "band", "band"], "lean_back_mm": [0.0, 10.0, 20.0],
               "below_top_mm": [10.0, 18.0, 26.0], "open_margin_mm": [8.0, 16.0, 24.0, 32.0],
               "lean_half_mm": [20.0, 25.0, 30.0], "tangential_mm": [-7.0, 0.0, 7.0], "radial_mm": [-8.0, 0.0, 8.0]},
    "side": {"part": ["tram", "dog", "near"], "side_z_tram": [40.0, 48.0, 56.0], "side_z_dog": [30.0, 36.0, 42.0],
             "open_margin_mm": [6.0, 14.0, 22.0], "radial_mm": [-8.0, -4.0, 0.0, 4.0]},
    "sitting": {"radial_mm": [-10.0, -5.0, 0.0, 5.0], "below_top_mm": [16.0, 23.0, 30.0],
                "open_pct": [40.0, 45.0, 55.0]},
}
PART_MARGIN = {"tram": -1000.0, "dog": 1000.0, "near": 25.0}


def state_params(params: dict, state: str, cfg: dict) -> dict:
    """params with the state's entry changed by one grid configuration."""
    st = dict(params["states"][state])
    for k, v in cfg.items():
        if k == "part":
            st["side_near_margin_mm"] = PART_MARGIN[v]
        elif k in ("side_z_tram", "side_z_dog"):
            st["side_z_mm"] = dict(st.get("side_z_mm") or {}) | {k.split("_")[-1]: v}
        else:
            st[k] = v
    return params | {"states": {**params["states"], state: st}}


def draw_configs(state: str, rng, k: int) -> list:
    grid = GRIDS.get(state)
    if not grid:
        return []
    out = []
    while len(out) < k:
        cfg = {name: vals[int(rng.integers(len(vals)))] for name, vals in grid.items()}
        if cfg not in out:
            out.append(cfg)
    return out


def candidates(det: dict, pan_xy, params: dict, configs: list) -> dict:
    """name -> (plan, configuration): p2 as configured, then each configuration on the detection's state."""
    from agentic_sim import real_plush as rp
    out = {"p2": (rp.grasp_plan(det, pan_xy, params), {})}
    for cfg in configs:
        out[json.dumps(cfg, sort_keys=True)] = (rp.grasp_plan(det, pan_xy, state_params(params, det["state"], cfg)), cfg)
    return out


# ---------------------------------------------------------------- one case

def _rig_class():
    import sim_plush_states as S

    class CaseRig(S.StateRig):
        """StateRig with the case's start rotation and plush physics (set before the settle)."""

        def __init__(self, case):
            self.case = case
            S.start_rotation, saved = (lambda *_a, **_k: start_matrix(case["start"])), S.start_rotation
            base_init = S.Rig.__init__

            def init(rig, scene_path=S.SCENE):
                base_init(rig, scene_path)
                for g in rig.sc.plush_geoms:
                    rig.m.geom_condim[g] = 6
                    rig.m.geom_friction[g] = [case["friction"], 0.005, case["roll"]]
                rig.m.body_mass[rig.sc.plush_body] *= case["mass_scale"]
                rig.m.body_inertia[rig.sc.plush_body] *= case["mass_scale"]
            S.Rig.__init__ = init
            try:
                super().__init__("sitting", 0.0, case["spot"])
            finally:
                S.Rig.__init__, S.start_rotation = base_init, saved
    return S, CaseRig


def run_case(case: dict, params: dict | None = None, k: int = 8) -> dict:
    from agentic_sim import real_plush as rp
    S, CaseRig = _rig_class()
    params = params or rp.grasp_params()
    t0 = time.time()
    rig = CaseRig(case)
    p0, R0 = rig.plush_pose()
    truth = true_state(R0)
    tilt = math.degrees(math.acos(min(1.0, abs(float(R0[2, 2])))))
    if case["family"] == "tilt_up" and truth == "side" and tilt < 70:
        truth = "tilted"     # part way to the back: the real D455 reads it tilted (84-86 mm high, 12/03)
    if case["family"] == "tilt_rear":
        truth = "tilted"     # resting on the tram's tail and the dog's head: the real tilted pose
    rng = np.random.default_rng([case["seed"], case["id"], 7])
    bgr, depth = rig.render()
    sen = case["sensor"]
    depth = d455_depth(depth, rng, sen["sigma_px"], sen["noise_mm"], sen["hole"])
    bgr = d455_colour(bgr, rng, sen["gain"], sen["bright"])
    cam = off_camera(rig.camera, case["cam_err"])
    _, plushes, _, info = rp.scene(bgr, depth, cam, None)
    rec = {"id": case["id"], "family": case["family"], "truth": truth, "spot": case["spot"],
           "settled_xy": [round(float(c), 4) for c in p0[:2]], "r_mm": round(math.hypot(*p0[:2]) * 1000),
           "case": case}
    near = [p for p in plushes if math.hypot(p["x"] - p0[0], p["y"] - p0[1]) < 0.08]
    if not near:
        return rec | {"seen": None, "why": info["plush"].get("rejected"), "trials": {}, "s": round(time.time() - t0, 1)}
    det = min(near, key=lambda p: math.hypot(p["x"] - p0[0], p["y"] - p0[1]))
    rec |= {"seen": det["state"], "height_mm": det["height_mm"], "size_mm": det["size_mm"],
            "top_size_mm": det["top_size_mm"], "yaw_deg": round(math.degrees(det["yaw"]), 1),
            "top_yaw_deg": round(math.degrees(det["top_yaw"]), 1),
            "lean_mm": round(1000 * math.hypot(*(np.asarray(det.get("top_xy") or (det["x"], det["y"])) -
                                                 (det["x"], det["y"]))), 1),
            "tilt_deg": round(tilt, 1)}
    if truth not in GRIDS:
        return rec | {"trials": {}, "s": round(time.time() - t0, 1)}
    # The grasps are planned for the true state: the rigid model reads 6-10 mm taller than the soft toy, so a rolled
    # side pose crosses the 70 mm side / tilted line far more often than on the real D455 (12/01: 14 / 14 right).
    det = dict(det, state=truth)
    if truth in ("side", "tilted") and "parts" not in det:
        det["parts"], det["tram_yaw"] = rp.side_parts(det, bgr, cam), rp.tram_axis(det, bgr, cam)
    plans = candidates(det, tuple(rig.ctrl.pan[:2]), params, draw_configs(truth, rng, k))
    snap_d, snap_c = copy.deepcopy(rig.d), copy.deepcopy(rig.ctrl)
    err = np.asarray(case["exec_err_mm"]) / 1000
    trials = {}
    for name, (plan, cfg) in plans.items():
        rig.d, rig.ctrl = copy.deepcopy(snap_d), copy.deepcopy(snap_c)
        out = S.execute(rig, dict(plan, xyz=(np.asarray(plan["xyz"]) + err).tolist()))
        radial = math.atan2(plan["xyz"][1] - rig.ctrl.pan[1], plan["xyz"][0] - rig.ctrl.pan[0])
        trials[name] = {k_: out.get(k_) for k_ in ("success", "lift_mm", "slip_mm", "error", "shift_on_descent_mm",
                                                    "ee_error_mm")} | {
            "cfg": cfg, "jaw_pct": round(float(jaw_pct(rig)), 1), "part": plan.get("part"),
            "open_pct": round(plan["open_pct"], 1),
            "yaw_off_radial_deg": round(math.degrees((plan["yaw"] - radial + math.pi) % (2 * math.pi) - math.pi), 1)}
    return rec | {"trials": trials, "s": round(time.time() - t0, 1)}


def jaw_pct(rig) -> float:
    from agentic_sim.real_joints import shared_to_lerobot
    return shared_to_lerobot(np.zeros(5), float(rig.d.qpos[rig.sc.jaw_qpos]))[5]


def _worker(args):
    case, params, k = args
    try:
        return run_case(case, params, k)
    except Exception as e:   # keep the batch going; the row says what broke
        return {"id": case["id"], "family": case["family"], "error": f"{type(e).__name__}: {e}"[:300], "case": case}


# ---------------------------------------------------------------- commands

def cmd_run(a):
    from agentic_sim.config import load
    from agentic_sim import real_plush as rp
    import sim_plush_states as S
    params = rp.grasp_params()
    if a.params:
        data = json.loads(Path(a.params).read_text())
        params = data.get("grasp", data)
    tray = tray_inner(load(S.SCENE))
    if a.tip:
        global TIP_RANGE
        TIP_RANGE = tuple(a.tip)
    cases = [sample_case(i, a.seed, tray, a.family) for i in range(a.start, a.start + a.cases)]
    if a.families:
        cases = [c for c in cases if c["family"] in a.families]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "trials.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}
    todo = [(c, params, a.k) for c in cases if c["id"] not in done]
    print(f"{len(todo)} cases to run ({len(done)} already in {path}), {a.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool, path.open("a") as f:
        for n, row in enumerate(pool.imap_unordered(_worker, todo), 1):
            f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)


def load_rows(out: Path) -> list:
    return [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines() if line.strip()]


def wilson(k: int, n: int, z: float = 1.0) -> tuple:
    """Success rate with a ~68 % Wilson interval (n small per cell)."""
    if not n:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def summarise(rows: list, min_n: int = 12) -> dict:
    """Per true state: p2, every grid value's marginal rate, the configurations tried at least min_n times."""
    out = {}
    for st in GRIDS:
        sub = [r for r in rows if r["truth"] == st and r.get("trials")]
        p2 = [r["trials"]["p2"]["success"] for r in sub if "p2" in r["trials"]]
        tri = [t for r in sub for n, t in r["trials"].items() if n != "p2"]
        marg = {name: {str(v): [sum(bool(t["success"]) for t in tri if t["cfg"].get(name) == v),
                                sum(1 for t in tri if t["cfg"].get(name) == v)] for v in vals}
                for name, vals in GRIDS[st].items()}
        per = {}
        for t in tri:
            key = json.dumps(t["cfg"], sort_keys=True)
            per.setdefault(key, [0, 0])
            per[key][0] += bool(t["success"])
            per[key][1] += 1
        best = sorted(((k, n, key) for key, (k, n) in per.items() if n >= min_n),
                      key=lambda x: -wilson(x[0], x[1])[1])[:8]
        out[st] = {"cases": len(sub), "p2": [sum(map(bool, p2)), len(p2)], "marginal": marg,
                   "best": [{"cfg": json.loads(key), "ok": k, "n": n} for k, n, key in best],
                   "any": [sum(any(t["success"] for t in r["trials"].values()) for r in sub), len(sub)]}
    return out


def cmd_report(a):
    rows = load_rows(a.out)
    broken = [r for r in rows if "error" in r and "trials" not in r]
    rows = [r for r in rows if "trials" in r]
    if a.tilt:
        rows = [r for r in rows if r.get("tilt_deg") is None or a.tilt[0] <= r["tilt_deg"] <= a.tilt[1]]
    print(f"{len(rows)} cases ({len(broken)} broken)")
    print("\nDetection (truth -> seen):")
    conf = {}
    for r in rows:
        conf.setdefault(r["truth"], {}).setdefault(r["seen"] or "none", 0)
        conf[r["truth"]][r["seen"] or "none"] += 1
    for t, d in sorted(conf.items()):
        print(f"  {t:9s} " + "  ".join(f"{k}:{v}" for k, v in sorted(d.items())))
    summ = summarise(rows, a.min_n)
    pct = lambda k, n: f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"  # noqa: E731
    for st, d in summ.items():
        print(f"\n== {st}: {d['cases']} cases; p2 {pct(*d['p2'])}; any tried grasp {pct(*d['any'])}")
        for name, vals in d["marginal"].items():
            print(f"  {name:15s} " + "   ".join(f"{v}: {pct(k, n)}" for v, (k, n) in vals.items()))
        print("  best configurations (tried >= %d times):" % a.min_n)
        for b in d["best"]:
            lo = wilson(b["ok"], b["n"])[1]
            print(f"    {pct(b['ok'], b['n'])}  (>= {100 * lo:.0f}%)  {b['cfg']}")
    print("\nNot detected:")
    for r in [r for r in rows if not r["seen"]][:15]:
        print(f"  #{r['id']} {r['family']}/{r['truth']} r {r['r_mm']} mm: {r.get('why')}")
    if a.json:
        Path(a.json).write_text(json.dumps(summ, ensure_ascii=False, indent=1))


REPLAY_FAMILY = {"sitting": "sitting", "side": "side", "tilted": "tilt_rear"}
HELD_PCT = 9.2                  # the real rule since 12/04: a closed jaw reading below this held nothing


def real_trials(path: Path, labels: list, states: list | None = None) -> list:
    """Real plush grasps of these version labels (outputs/grasp_trials.jsonl), each with its state and outcome."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {}
        st = (r.get("plan") or {}).get("state") or r.get("seen_state")
        if r.get("object") != "plush" or r.get("version") not in labels or st not in REPLAY_FAMILY:
            continue
        if states and st not in states:
            continue
        ok = bool(r.get("success")) and float(r.get("gripper_pct", 99)) >= HELD_PCT
        rows.append({"time": r["time"], "version": r["version"], "state": st, "xy": [r["x"], r["y"]], "real_ok": ok})
    return rows


def replay_cases(trials: list, n: int, seed: int, tray: dict, margin: float = 0.045) -> list:
    """n simulated cases per real trial: the trial's state as its sim pose family, at the trial's spot (pulled inside
    the sim tray by margin when the real tray sat elsewhere), heading and noise drawn per case."""
    c, s = math.cos(tray["yaw"]), math.sin(tray["yaw"])
    rot = np.array([[c, -s], [s, c]])
    cases = []
    for i, t in enumerate(trials):
        local = rot.T @ (np.asarray(t["xy"], float) - tray["c"])
        local = np.clip(local, -(tray["half"] - margin), tray["half"] - margin)
        spot = [round(float(v), 4) for v in tray["c"] + rot @ local]
        for j in range(n):
            case = sample_case(i * n + j, seed, tray, REPLAY_FAMILY[t["state"]])
            case["spot"], case["trial"] = spot, i
            cases.append(case)
    return cases


def agreement(trials: list, rows: list) -> dict:
    """Per real trial the simulated success rate at its spot; per state the real k/n, the sim rate and how often the
    sim's majority call matches the real outcome."""
    per = {}
    for r in rows:
        t = r["case"]["trial"]
        res = (r.get("trials") or {}).get("p2")
        if res is not None:
            per.setdefault(t, []).append(bool(res["success"]))
    out = {}
    for i, t in enumerate(trials):
        sims = per.get(i, [])
        t["sim"] = [sum(sims), len(sims)]
        d = out.setdefault(t["state"], {"real": [0, 0], "sim": [0, 0], "match": [0, 0]})
        d["real"][0] += t["real_ok"]
        d["real"][1] += 1
        d["sim"][0] += sum(sims)
        d["sim"][1] += len(sims)
        if sims:
            d["match"][0] += (sum(sims) / len(sims) >= 0.5) == t["real_ok"]
            d["match"][1] += 1
    return out


def cmd_replay(a):
    """Does the simulation agree with the real arm? Replay real grasps of one version in MuJoCo with that version's
    parameters and compare outcomes trial by trial (grasp-refine: check this before trusting a sim study)."""
    from agentic_sim.config import load
    from agentic_sim import real_plush as rp
    import sim_plush_states as S
    params = rp.grasp_params()
    if a.params:
        data = json.loads(Path(a.params).read_text())
        params = data.get("grasp", data)
    trials = real_trials(a.trials, a.label, a.states)
    if not trials:
        raise SystemExit(f"no real plush trials labelled {a.label}")
    cases = replay_cases(trials, a.n, a.seed, tray_inner(load(S.SCENE)))
    print(f"{len(trials)} real trials x {a.n} sim cases, params {params.get('version')}, {a.workers} workers", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(_worker, [(c, params, 0) for c in cases]))
    summ = agreement(trials, rows)
    pct = lambda k, n: f"{k}/{n}" + (f" ({100 * k / n:.0f}%)" if n else "")  # noqa: E731
    for st, d in summ.items():
        print(f"{st:8s} real {pct(*d['real'])}   sim {pct(*d['sim'])}   sim majority matches real {pct(*d['match'])}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"labels": a.label, "params": params.get("version"), "summary": summ,
                                     "trials": trials}, ensure_ascii=False, indent=1))


def cmd_real(a):
    """The detector on the saved real frames (12/01 plush check): the numbers the sensor model should match."""
    import cv2  # noqa: F401
    from agentic_sim import real_plush as rp
    from agentic_sim.real_place import camera_from_pose
    cam = camera_from_pose(str(a.pose))
    for f in sorted(a.frames.glob("*.npz")):
        z = np.load(f)
        _, pl, _, info = rp.scene(z["bgr"], z["depth"], cam, None)
        for p in pl:
            print(f"{f.stem}: {p['state']:7s} h {p['height_mm']:5.1f}  footprint {p['size_mm']}  top {p['top_size_mm']}"
                  f"  yaw {math.degrees(p['yaw']):4.0f}  top_yaw {math.degrees(p['top_yaw']):4.0f}")
        if not pl:
            print(f"{f.stem}: none ({info['plush'].get('rejected')})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cases", type=int, default=600)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--seed", type=int, default=261203)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--families", nargs="+", help="only cases of these pose families (sitting side tilted drop)")
    r.add_argument("--family", help="every case of this pose family (tilt_rear: the real tilted pose; tilt_up: the older guess)")
    r.add_argument("--tip", type=float, nargs=2, help="tilt_up start tip range in degrees (default 60 85)")
    r.add_argument("--k", type=int, default=8, help="grid configurations per case besides p2")
    r.add_argument("--params", help="a JSON with the grasp parameters (its 'grasp' or the object itself)")
    r.add_argument("--out", type=Path, required=True)
    rp_ = sub.add_parser("report")
    rp_.add_argument("out", type=Path)
    rp_.add_argument("--min-n", type=int, default=12, help="configurations tried at least this often are ranked")
    rp_.add_argument("--json", help="write the summary here")
    rp_.add_argument("--tilt", type=float, nargs=2, help="only cases whose settled tilt (deg) is in this range")
    rl = sub.add_parser("real")
    rl.add_argument("--frames", type=Path, default=Path("outputs/d455/plush-check-261201"))
    rl.add_argument("--pose", type=Path, default=Path("outputs/d455/pose_261201_b.json"))
    rr = sub.add_parser("replay", help="real grasps of one version replayed in MuJoCo: does the sim agree?")
    rr.add_argument("--trials", type=Path, default=Path("outputs/grasp_trials.jsonl"))
    rr.add_argument("--label", nargs="+", required=True, help="the real runs' version labels (LABEL=...)")
    rr.add_argument("--states", nargs="+", choices=sorted(REPLAY_FAMILY), help="only these states")
    rr.add_argument("--params", help="the parameters those runs used (default: configs/real_plush.json or PLUSH_GRASP)")
    rr.add_argument("--n", type=int, default=8, help="sim cases per real trial")
    rr.add_argument("--seed", type=int, default=261207)
    rr.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    rr.add_argument("--out", type=Path, help="write the per-trial comparison here (JSON)")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "real": cmd_real, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
