#!/usr/bin/env python3
"""The plush program grasp per resting state in MuJoCo: sitting, tilted, on its side (12/01 p1 and refinements).

  MENAGERIE_DIR=... MUJOCO_GL=egl uv run --with opencv-python-headless tools/sim_plush_states.py baseline
  ... tools/sim_plush_states.py sweep --state side --param radial_mm --values -20 -10 0 10
  ... tools/sim_plush_states.py baseline --params outputs/grasp_map/plush_p2_proposal.json --json out.json

Per trial: the plush is put down in a resting state (sitting: upright; side: rolled 90 deg about the tram's long
axis, either way; tilted: pitched about its width so the tram leans up on its cab end and the dog's head goes down to
the floor), at a yaw and a spot of the pink tray corner, and left to settle. The D455 colour and depth frames are
rendered from the scene's sensor camera (sensor_cameras.global, 640 x 480 at the D455's 640 x 480 focal length) and go
through the real detector (agentic_sim.real_plush.scene: resting state, head, side parts); the real
agentic_sim.real_plush.grasp_plan turns the detection into the grasp, executed with the plan's opening, hover and lift
by the shared EE controller (tools/sim_plush_grasp.py Rig). Success as there: the plush rose >= 45 mm and slipped
< 5 mm in the 1 s hold with the moving jaw on it.

Limits: the plush is rigid primitives (a rounded box and an ellipsoid head); the real toy is soft (it squeezes, so a
grasp that only pinches it here may hold there, and a jaw pressing into it here may slide off there); contacts use
MuJoCo's soft-contact defaults; the D455 is rendered without noise, smoothing or lens distortion, and without the
CORR / sag of the real arm (the plan is executed exactly). The tilted pose is the settled result of one starting
pitch, not every way the toy leans.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import cv2  # noqa: E402

from agentic_sim import plush as P  # noqa: E402
from agentic_sim import real_plush as rp  # noqa: E402
from agentic_sim.config import load, v  # noqa: E402
from agentic_sim.real_d455 import Camera  # noqa: E402
from agentic_sim.real_joints import shared_to_lerobot  # noqa: E402
from sim_plush_grasp import HOLD_S, SCENE, Rig  # noqa: E402

FY = 383.4            # D455 colour focal length at 640 x 480 (librealsense, 12/01)
SPOTS = ((0.215, 0.130), (0.245, 0.150), (0.250, 0.105))   # pink tray corner area (scene layout)
YAWS = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
TILT_PITCH_DEG = 140.0  # start pitch; the rigid model settles standing on a tram end (94 mm; the soft real toy leans, 84-91)


def rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def start_rotation(state: str, yaw: float, side_sign: int = 1) -> np.ndarray:
    if state == "sitting":
        return rot("z", yaw)
    if state == "side":
        return rot("z", yaw) @ rot("x", 90.0 * side_sign)
    if state == "tilted":
        return rot("z", yaw) @ rot("y", TILT_PITCH_DEG)
    raise ValueError(state)


def plush_points(m, d, body) -> np.ndarray:
    """Points on the plush's collision geoms (world), for its lowest point."""
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not m.geom_contype[g]:
            continue
        R, p, s = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * s
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
            local = np.array([[s[0] * math.cos(q), s[0] * math.sin(q), z] for q in ang for z in (-s[1], s[1])])
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            u = np.random.default_rng(0).normal(size=(200, 3))
            local = u / np.linalg.norm(u, axis=1, keepdims=True) * s
        else:
            continue
        pts.append(local @ R.T + p)
    return np.concatenate(pts)


class StateRig(Rig):
    """Rig with the plush put down in a resting state and the D455 rendered from the scene's sensor camera."""

    def __init__(self, state, yaw, spot, side_sign=1, scene_path=SCENE):
        super().__init__(scene_path)
        self.floor = put_down(self, state, yaw, spot, side_sign)
        self.cam_id, self.camera = sensor_camera(self, load(scene_path))

    def render(self):
        return render_d455(self, self.cam_id)


def put_down(rig, state, yaw, spot, side_sign=1) -> float:
    """Drop the plush in a resting state at a spot (mount frame, m) and let it settle; returns the tray floor z.
    Works on any rig with m, d, sc and hold_steps (this file's StateRig, tools/sim_plush_collect.py SimRig)."""
    m, d, sc = rig.m, rig.d, rig.sc
    q = sc.plush_qpos
    R = start_rotation(state, yaw, side_sign)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.ravel())
    floor = float(d.qpos[q + 2]) - 0.0005           # the tray floor the scene put it on
    d.qpos[q:q + 3] = [spot[0], spot[1], 0.3]
    d.qpos[q + 3:q + 7] = quat
    d.qvel[sc.plush_qvel:sc.plush_qvel + 6] = 0
    mujoco.mj_forward(m, d)
    low = plush_points(m, d, sc.plush_body)[:, 2].min()
    d.qpos[q + 2] += floor + 0.002 - low
    mujoco.mj_forward(m, d)
    rig.hold_steps(2.0)                             # settle
    return floor


def sensor_camera(rig, scene: dict):
    """Point the model's global camera at the scene's D455 pose with the 640 x 480 focal length; (camera id, the
    real detector's Camera)."""
    m = rig.m
    cam_cfg = scene["sensor_cameras"]["global"]
    cam_t = np.array(v(cam_cfg["pos"]), float)
    cam_R = np.array(v(cam_cfg["rot"]), float)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "global_cam")
    m.cam_fovy[cid] = math.degrees(2 * math.atan(240 / FY))
    m.cam_pos[cid] = cam_t
    cq = np.zeros(4)
    mujoco.mju_mat2Quat(cq, np.column_stack([cam_R[:, 0], -cam_R[:, 1], -cam_R[:, 2]]).ravel())
    m.cam_quat[cid] = cq
    return cid, Camera({"fx": FY, "fy": FY, "cx": 319.5, "cy": 239.5}, cam_R, cam_t)


def robot_geoms(m):
    base = m.body("base").id

    def under(b):
        while b > 0:
            if b == base:
                return True
            b = m.body_parentid[b]
        return False
    return [g for g in range(m.ngeom) if under(m.geom_bodyid[g])]


def render_d455(rig, cam_id):
    """D455 colour + depth (metres along the optical axis) with the arm left out: the real looks are taken with
    the arm folded at park or its own points masked (the standby pose here hovers beside the plush)."""
    m, d = rig.m, rig.d
    mujoco.mj_forward(m, d)
    hide = robot_geoms(m)
    saved = m.geom_rgba[hide].copy(), m.geom_matid[hide].copy()
    m.geom_rgba[hide, 3] = 0.0
    m.geom_matid[hide] = -1
    r = mujoco.Renderer(m, 480, 640)
    try:
        r.update_scene(d, camera=cam_id)
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(d, camera=cam_id)
        depth = r.render().astype(np.float32)
    finally:
        r.close()
        m.geom_rgba[hide], m.geom_matid[hide] = saved
    depth[depth > 3.0] = 0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth


def program_plan(rig, scene: dict, params: dict | None = None):
    """The real program grasp for a rig's settled scene: render the D455 view, run the real detector, plan with
    agentic_sim.real_plush.grasp_plan (default: configs/real_plush.json). The global camera is put back afterwards
    (the ACT recorder renders it at its own focal length). (plan or None, detection or None)."""
    m = rig.m
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "global_cam")
    saved = m.cam_fovy[cid].copy(), m.cam_pos[cid].copy(), m.cam_quat[cid].copy()
    try:
        cid, camera = sensor_camera(rig, scene)
        bgr, depth = render_d455(rig, cid)
        _, plushes, _, _ = rp.scene(bgr, depth, camera, None)
    finally:
        m.cam_fovy[cid], m.cam_pos[cid], m.cam_quat[cid] = saved
        mujoco.mj_forward(m, rig.d)
    if not plushes:
        return None, None
    true_xy = rig.plush_pose()[0][:2]
    det = min(plushes, key=lambda p: math.hypot(p["x"] - true_xy[0], p["y"] - true_xy[1]))
    return rp.grasp_plan(det, tuple(rig.ctrl.pan[:2]), params or rp.grasp_params()), det


def jaw_angle(pct: float) -> float:
    """Shared jaw angle (rad) for a LeRobot gripper percentage."""
    angles = np.linspace(-0.2, 1.75, 400)
    pcts = np.array([shared_to_lerobot(np.zeros(5), a)[5] for a in angles])
    order = np.argsort(pcts)
    return float(np.interp(pct, pcts[order], angles[order]))


def detect(rig: StateRig):
    bgr, depth = rig.render()
    _, plushes, _, info = rp.scene(bgr, depth, rig.camera, None)
    true_xy = rig.plush_pose()[0][:2]
    if not plushes:
        return None, info
    return min(plushes, key=lambda p: math.hypot(p["x"] - true_xy[0], p["y"] - true_xy[1])), info


def execute(rig: StateRig, plan: dict) -> dict:
    ee = np.array(plan["xyz"], float)
    pan = rig.ctrl.pan
    radial = math.atan2(ee[1] - pan[1], ee[0] - pan[0]) + rig.ctrl.p.finger_heading
    yaw_off = (plan["yaw"] - radial + math.pi) % (2 * math.pi) - math.pi
    p0, _ = rig.plush_pose()
    out = {}
    try:
        rig.jaw_to(jaw_angle(plan["open_pct"]))
        above = np.array([ee[0], ee[1], max(plan["hover_z"], ee[2] + 0.03)])
        rig.move_to(above, yaw_off)
        rig.move_to(ee, yaw_off, speed=0.03)
        out["shift_on_descent_mm"] = round(float(np.linalg.norm(rig.plush_pose()[0][:2] - p0[:2])) * 1000, 1)
        out["ee_error_mm"] = round(float(np.linalg.norm(rig.ee() - ee)) * 1000, 1)
        rig.jaw_to(rig.ctrl.p.gripper_closed)
        out["contacts_closed"] = rig.finger_contacts()
        rig.move_to(np.array([ee[0], ee[1], plan["lift_z"]]), yaw_off, speed=0.03)
        rel0 = rig.plush_in_gripper()
        rig.hold_steps(HOLD_S)
        p1, _ = rig.plush_pose()
        slip = float(np.linalg.norm(rig.plush_in_gripper() - rel0))
        held = rig.finger_contacts()
        out.update({"lift_mm": round(float(p1[2] - p0[2]) * 1000, 1), "slip_mm": round(slip * 1000, 2),
                    "contacts_held": held})
        out["success"] = out["lift_mm"] >= 45 and slip < 0.005 and bool(held["moving"])
    except RuntimeError as e:     # the controller refused a target (unreachable / too low)
        out.update({"success": False, "error": str(e)[:120]})
    return out


def trial(state, yaw, spot, params, side_sign=1) -> dict:
    rig = StateRig(state, yaw, spot, side_sign)
    det, info = detect(rig)
    rec = {"start": state, "yaw": yaw, "spot": list(spot), "side_sign": side_sign}
    if det is None:
        return rec | {"seen": None, "success": False, "error": f"not detected: {info['plush'].get('rejected')}"}
    plan = rp.grasp_plan(det, tuple(rig.ctrl.pan[:2]), params)
    rec |= {"seen": det["state"], "height_mm": det["height_mm"], "part": plan.get("part"),
            "grasp_mm": [round(c * 1000, 1) for c in plan["xyz"]]}
    return rec | execute(rig, plan)


def params_with(base: dict, state: str, **change) -> dict:
    p = copy.deepcopy(base)
    p.setdefault("states", {}).setdefault(state, {}).update(change)
    return p


def cases(state, yaws=YAWS, spots=SPOTS):
    signs = (1, -1) if state == "side" else (1,)
    return [(y, s, g) for s in spots for y in yaws for g in signs]


def summary(rows):
    by = {}
    for r in rows:
        k = r.get("seen") or "not_detected"
        by.setdefault(k, [0, 0])
        by[k][0] += bool(r["success"])
        by[k][1] += 1
    return {k: f"{a}/{n}" for k, (a, n) in sorted(by.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("baseline", "sweep"))
    ap.add_argument("--states", nargs="+", default=["sitting", "tilted", "side"])
    ap.add_argument("--state", help="sweep: the state whose parameter is swept")
    ap.add_argument("--param", help="sweep: radial_mm, tangential_mm, below_top_mm, open_pct, side_z_dog, side_z_tram")
    ap.add_argument("--values", nargs="+", type=float)
    ap.add_argument("--yaws", nargs="+", type=float, default=list(YAWS))
    ap.add_argument("--spots", type=int, default=len(SPOTS), help="how many of SPOTS")
    ap.add_argument("--params", help="a JSON with a grasp parameter set (its 'grasp' or the object itself)")
    ap.add_argument("--json", help="write every trial here")
    a = ap.parse_args()
    base = rp.grasp_params()
    if a.params:
        data = json.loads(Path(a.params).read_text())
        base = data.get("grasp", data)
    spots = SPOTS[:a.spots]
    rows = []
    if a.command == "baseline":
        for state in a.states:
            for yaw, spot, sign in cases(state, a.yaws, spots):
                r = trial(state, yaw, spot, base, sign)
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("start", "seen", "yaw", "spot", "side_sign", "height_mm",
                                                        "part", "success", "lift_mm", "slip_mm", "error")}), flush=True)
            sub = [r for r in rows if r["start"] == state]
            print(f"== {state} start: seen {summary(sub)}", flush=True)
    else:
        for val in a.values:
            if a.param in ("side_z_dog", "side_z_tram"):
                z = dict(base["states"][a.state]["side_z_mm"]) | {a.param.split("_")[-1]: val}
                p = params_with(base, a.state, side_z_mm=z)
            else:
                p = params_with(base, a.state, **{a.param: val})
            sub = [trial(a.state, y, s, p, g) | {"value": val} for y, s, g in cases(a.state, a.yaws, spots)]
            rows += sub
            ok = [r for r in sub if r.get("seen") == a.state]
            print(f"{a.param} {val:+6.1f}: {sum(r['success'] for r in ok)}/{len(ok)} (seen as {a.state}; "
                  f"all {sum(r['success'] for r in sub)}/{len(sub)})", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
