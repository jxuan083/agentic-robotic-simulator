"""Set the simulated plush's resting pose by hand, to match a real photo (grasp-refine step 0: does the sim agree?).

A slider window (heading, fall-back angle, sideways lean, position) next to a MuJoCo window of the lab scene:

  MENAGERIE_DIR=$PWD/outputs/mujoco_menagerie uv run --with opencv-python-headless tools/sim_plush_pose.py [out.json]


放開滑桿就重新擺放。「自然落下」勾選時，照角度放下後讓物理跑 2 秒，看它最後停在哪；
不勾時，照角度原樣擺著（看你要的姿勢，不管穩不穩）。「存檔」寫入 JSON（角度、位置、高度、哪些部位著地）。
"""
import json
import sys
import threading
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import sim_plush_study as ST  # noqa: E402
from agentic_sim.config import load  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/grasp_map/plush_pose.json")
S, CaseRig = ST._rig_class()
TRAY = ST.tray_inner(load(S.SCENE))
C0 = [float(v) for v in TRAY["c"]]
START = {"z": 104.0, "y": -120.0, "x": 0.0}         # the real tilted pose (12/05, set by the operator)

rig = CaseRig({"id": 0, "seed": 0, "family": "probe", "start": START, "spot": C0,
               "roll": 0.02, "friction": 0.95, "mass_scale": 1.0})
m, d, sc = rig.m, rig.d, rig.sc
ARM = [g for g in range(m.ngeom)
       if m.geom_bodyid[g] != 0 and not any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "").lower()
                                            for k in ("plush", "storage", "tray", "block", "cube", "table", "floor"))]
ARM_RGBA = m.geom_rgba[ARM].copy()
state = {"busy": False}


def place(start, spot, settle):
    q = sc.plush_qpos
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, ST.start_matrix(start).ravel())
    d.qpos[q:q + 3] = [spot[0], spot[1], 0.3]
    d.qpos[q + 3:q + 7] = quat
    d.qvel[sc.plush_qvel:sc.plush_qvel + 6] = 0
    mujoco.mj_forward(m, d)
    low = S.plush_points(m, d, sc.plush_body)[:, 2].min()
    d.qpos[q + 2] += rig.floor + 0.002 - low
    mujoco.mj_forward(m, d)
    if settle:
        rig.hold_steps(2.0)
    else:
        mujoco.mj_forward(m, d)


def report():
    h = (S.plush_points(m, d, sc.plush_body)[:, 2].max() - rig.floor) * 1000
    names = {"plush_head": "狗頭", "plush_body_x": "電車", "plush_body_y": "電車",
             "plush_corner_0": "電車角", "plush_corner_1": "電車角", "plush_corner_2": "電車角", "plush_corner_3": "電車角"}
    touch = set()
    for i in range(d.ncon):
        c = d.contact[i]
        for g in (c.geom1, c.geom2):
            if g in sc.plush_geoms:
                touch.add(names.get(m.geom(g).name, m.geom(g).name))
    return round(float(h), 1), sorted(touch)


root = tk.Tk()
root.title("玩偶姿勢調整")
vars_ = {}
rows = [("z", "朝向（繞垂直軸）", 0, 360, START["z"]),
        ("y", "往後倒的角度", -180, 180, START["y"]),
        ("x", "側歪／再往後仰", -90, 90, START["x"]),
        ("px", "位置：前後（mm）", -120, 120, 0),
        ("py", "位置：左右（mm）", -90, 90, 0)]
for k, label, lo, hi, v in rows:
    vars_[k] = tk.DoubleVar(value=v)
    s = tk.Scale(root, label=label, from_=lo, to=hi, orient="horizontal", length=420, resolution=1, variable=vars_[k])
    s.pack(padx=10)
    s.bind("<ButtonRelease-1>", lambda _e: apply())
settle = tk.BooleanVar(value=True)
hide = tk.BooleanVar(value=True)
tk.Checkbutton(root, text="自然落下（跑 2 秒物理）", variable=settle, command=lambda: apply()).pack(anchor="w", padx=10)
tk.Checkbutton(root, text="隱藏手臂", variable=hide, command=lambda: apply_hide()).pack(anchor="w", padx=10)
info = tk.Label(root, text="", justify="left", font=("Noto Sans CJK TC", 12))
info.pack(anchor="w", padx=10, pady=6)
bar = tk.Frame(root)
bar.pack(pady=6)
viewer = None


def cur():
    start = {k: float(vars_[k].get()) for k in ("z", "y", "x")}
    spot = [C0[0] + vars_["px"].get() / 1000, C0[1] + vars_["py"].get() / 1000]
    return start, spot


def apply():
    start, spot = cur()
    with viewer.lock():
        place(start, spot, settle.get())
        h, touch = report()
    info.config(text=f"高度 {h} mm　著地：{'、'.join(touch) or '（懸空）'}\n"
                     f"朝向 {start['z']:.0f}°　往後倒 {start['y']:.0f}°　側歪 {start['x']:.0f}°")


def apply_hide():
    with viewer.lock():
        m.geom_rgba[ARM, 3] = 0.0 if hide.get() else ARM_RGBA[:, 3]


def save():
    start, spot = cur()
    h, touch = report()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"start": start, "spot": spot, "settle": settle.get(), "height_mm": h,
                               "touching": touch}, ensure_ascii=False, indent=1))
    info.config(text=info.cget("text") + f"\n已存檔：{OUT.name}")


def reset():
    for k, _l, _lo, _hi, v in rows:
        vars_[k].set(v)
    apply()


tk.Button(bar, text="重新放下", command=apply).pack(side="left", padx=4)
tk.Button(bar, text="回到預設", command=reset).pack(side="left", padx=4)
tk.Button(bar, text="存檔", command=save).pack(side="left", padx=4)

viewer = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
p0, _ = rig.plush_pose()
viewer.cam.lookat[:] = [C0[0], C0[1], rig.floor + 0.04]
viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 110, -12, 0.40
viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE
apply_hide()
apply()


def tick():
    if not viewer.is_running():
        root.destroy()
        return
    viewer.sync()
    root.after(40, tick)


root.protocol("WM_DELETE_WINDOW", lambda: (viewer.close(), root.destroy()))
tick()
root.mainloop()
