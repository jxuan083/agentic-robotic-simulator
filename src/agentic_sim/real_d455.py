"""D455 block localisation in the arm's mount frame (finals): aligned depth finds the blocks, colour names them.

Mount frame of the right follower: +X forward, +Y left, +Z up, origin on the table below the base, metres.
The camera pose (mount_from_color: R, t with columns = camera x / y / z axes) comes from
tools/finals_calib.py (arm depth vs SO-101 meshes + table plane), so a re-mounted camera only needs a new pose.

Per frame: the bare table height (median of the table pixels outside the trays) is measured and taken off, so a
few mm of depth bias do not matter. Pixels higher than TOP_MIN above the table (above both tray rims, below a block
on the table) form the candidates; each connected part keeps only its top face (within TOP_BAND of its highest part),
which is cast onto the top plane; a minimum-area rectangle gives the centre and the yaw (mod 90 deg). A part whose
rectangle is not block-sized is rejected (tray rim, a hand, the arm). The colour is the median hue / saturation /
value of the top face, named by the nearest entry of COLOR_REF (the finals palette: 8 colours); far from every entry
it is "unknown". A block without depth (holes over its top) is not reported.

The depth top face loses its edges where the depth is smoothed (dim light, dark tops, far blocks): 12/01 evening at
two thirds of the afternoon brightness the tops measured 13-22 mm instead of 22-30 and blocks were rejected as too
small or missed. So once a part has a block colour, the pixels of that colour around it that stand more than GROW_MIN
over the table and are about as bright as its top are added back to its top face (_grow_by_colour): depth decides
what is a block (TOP_MIN keeps the tray rims out), colour decides how big its top is. On the 12/01 frames: dim 3 -> 6
of 7 blocks found, tops 28-35 mm (block 29.5), centres within 4 mm of the depth-only ones in good light.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

EDGE_M = 0.0295
TOP_MIN = 0.026              # above the beige rim (~23 mm), below a block lying on the table (29.5 mm)
TOP_MAX = 0.045              # one block (29.5 mm) on a tray floor; grippers / hands above are not blocks
TOP_BAND = 0.008
MOUNT_TABLE_Z = -0.0016      # the table in the mount frame (tools/finals_calib.py TABLE_Z): the depth is scaled so the
                             # table lies here (table_scale) and a z_top is the height over it plus this
SEED_LOW = 0.018             # a block-coloured seed may start this low (blurred tops in dim light)
# D455_SEED_LOW_MM: 12/08 finals venue (black cloth, warm light) block tops in the pink tray's middle read 13-17 mm and
# were missed; 15 mm found them in 11 saved frames with no extra block, 14 mm already took the pink floor for red.
SEED_LOW = float(os.environ.get("D455_SEED_LOW_MM", SEED_LOW * 1000)) / 1000
# D455_RED_MIN_SAT: 12/08 finals venue, warm light: the pink tray and its rim (S 60-85) sit within COLOR_TOL of the site's
# red (S 132) and the right rim sometimes read as a red block; the red blocks there read S 128-177. 0 = off.
RED_MIN_SAT = float(os.environ.get("D455_RED_MIN_SAT", 0))
LOW_SEED_CLEAR_M = 0.050     # ... when nothing taller than this is within 5 px (a gripper's tips are not blocks)
OVER_M, OVER_PX = 0.050, 400   # tray pixels higher than this: something over the trays may hide blocks
# D455_OVER_PX: a site whose trays sit close to the park pose. 12/08 finals venue: the parked arm's wrist and jaw stood
# over the trays' near corners (outside the rounded trays, inside their corner quads): 497 px at park, so every look
# read occluded; a hand over a tray is thousands of pixels at this camera height. Masking the arm at park instead
# (real_plush.scene arm=) left an unmasked arm part that read as a tilted plush on the competition arm.
OVER_PX = int(os.environ.get("D455_OVER_PX", OVER_PX))
SPLIT_M = 0.048             # a same-colour part longer than this is two or more touching blocks
SIDE_M = (0.016, 0.042)      # accepted rectangle sides  # 16: far, dark (blue) tops lose ~8 mm to depth edge smoothing
MIN_PX = 15                  # a seed: depth smoothing can leave a dark top only a few pixels over TOP_MIN
GROW_MIN = 0.022             # colour pixels added to a top face stand this high: its blurred edge, not the lower side faces
GROW_MIN_LOW = 0.012         # second pass when the top is still small (a depth cone: dark or blurred tops)
GROW_RETRY_SIDE = 0.022      # ... i.e. its short side under this
GROW_V_DROP = 15             # ... and are at most this much darker (V) than the seed: side faces seen at an angle are darker
GROW_PX = 14                 # ... within this many pixels of the depth seed (about half a block at 0.55 m)
# OpenCV HSV (H 0-180) of the block tops seen by the D455; red / blue / yellow from the 11/25 lab frames, the
# others first guesses from the palette (tools/finals_reach.py preview prints the measured values to refine them)
COLOR_REF = {   # D455 median HSV, 11/26 night light: mean of the pink- and beige-tray snapshots (1a)
    "red": (177, 220, 190), "orange": (10, 181, 213), "yellow": (21, 175, 206), "light_green": (36, 132, 155),
    "dark_green": (52, 143, 113), "cyan": (89, 196, 150), "blue": (100, 255, 160), "purple": (136, 78, 148),
}


def apply_palette(path=None) -> dict:
    """A site palette (rig-setup's recognition check: another room's light and table shift the block colours):
    {"red": [h, s, v], ...} from tools/d455_check.py --fit-palette, merged over COLOR_REF in place. D455_PALETTE=<json>
    loads it at import, so every tool of this terminal (preview, task server, grasp map) classifies with it."""
    path = path or os.environ.get("D455_PALETTE", "").strip()
    if not path:
        return COLOR_REF
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, hsv in data.get("palette", data).items():
        if name in COLOR_REF:
            COLOR_REF[name] = tuple(float(x) for x in hsv)
    return COLOR_REF


apply_palette()
MIN_SAT = 40
MIN_VAL = 45
COLOR_TOL = 1.0
LABEL = {"red": (40, 40, 230), "orange": (20, 130, 255), "yellow": (30, 210, 230), "light_green": (60, 220, 160),
         "dark_green": (40, 120, 30), "cyan": (200, 200, 40), "blue": (230, 120, 30), "purple": (180, 60, 140),
         "unknown": (128, 128, 128)}


def classify(hsv):
    """(name, distance) of the nearest reference colour; hue is circular, low-saturation pixels weigh hue less."""
    h, s, v = (float(x) for x in hsv)
    best = ("unknown", 1e9)
    for name, (rh, rs, rv) in COLOR_REF.items():
        dh = min(abs(h - rh), 180 - abs(h - rh)) / 12.0
        d = math.sqrt((dh * min(1.0, s / 90.0)) ** 2 + ((s - rs) / 90.0) ** 2 + ((v - rv) / 110.0) ** 2)
        if d < best[1]:
            best = (name, d)
    if s < MIN_SAT or v < MIN_VAL:  # grey / white (rims, the arm) or black (grippers, cables, shadow):
        return ("unknown", best[1])  # the palette's least saturated (purple) is S 65+, darkest (dark green) V 99+
    if best[0] == "red" and s < RED_MIN_SAT:   # the pink tray / its rim under a warm light (D455_RED_MIN_SAT)
        return ("unknown", best[1])
    return best if best[1] <= COLOR_TOL else ("unknown", best[1])


class Camera:
    def __init__(self, intrinsics: dict, R, t):
        self.fx, self.fy, self.cx, self.cy = (float(intrinsics[k]) for k in ("fx", "fy", "cx", "cy"))
        self.R = np.asarray(R, float)
        self.t = np.asarray(t, float)

    def rays(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        d = np.stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))], 1)
        return d @ self.R.T

    def on_plane(self, uv, z):
        d = self.rays(uv)
        s = (z - self.t[2]) / d[:, 2]
        return self.t + s[:, None] * d

    def points(self, uv, depth_m):
        uv = np.asarray(uv, float).reshape(-1, 2)
        z = np.asarray(depth_m, float).reshape(-1)
        pc = np.stack([(uv[:, 0] - self.cx) / self.fx * z, (uv[:, 1] - self.cy) / self.fy * z, z], 1)
        return pc @ self.R.T + self.t

    def project(self, xyz):
        c = (np.asarray(xyz, float).reshape(-1, 3) - self.t) @ self.R
        return np.stack([self.fx * c[:, 0] / c[:, 2] + self.cx, self.fy * c[:, 1] / c[:, 2] + self.cy], 1)

    def height_map(self, depth_m):
        """Mount-frame z of every colour pixel (nan without depth)."""
        h, w = depth_m.shape
        if not hasattr(self, "_grid") or self._grid[0].shape != (h, w):
            vv, uu = np.mgrid[0:h, 0:w]
            self._grid = ((uu - self.cx) / self.fx, (vv - self.cy) / self.fy)
        gx, gy = self._grid
        z = depth_m
        Z = self.R[2, 0] * gx * z + self.R[2, 1] * gy * z + self.R[2, 2] * z + self.t[2]
        return np.where(depth_m > 0.15, Z, np.nan)


def edge_yaw(bgr_f, cam, centre_xyz, ref_hsv, radius_px=16):
    """Block yaw (rad, mod 90 deg) from the colour edges around the block: gradients of the distance to the block's
    own colour, angles folded by four (a square repeats every 90 deg), weighted by gradient strength, then turned
    from image angle to the mount frame on the top plane. None when the edges are too weak."""
    u0, v0 = cam.project([centre_xyz])[0]
    h, w = bgr_f.shape[:2]
    x0, x1 = int(max(u0 - radius_px, 1)), int(min(u0 + radius_px, w - 2))
    y0, y1 = int(max(v0 - radius_px, 1)), int(min(v0 + radius_px, h - 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = bgr_f[y0 - 1:y1 + 1, x0 - 1:x1 + 1]
    hsv = cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    dh = np.abs(hsv[..., 0] - ref_hsv[0])
    dh = np.minimum(dh, 180 - dh) / 12.0
    dist = np.sqrt(dh ** 2 + ((hsv[..., 1] - ref_hsv[1]) / 90.0) ** 2 + ((hsv[..., 2] - ref_hsv[2]) / 110.0) ** 2)
    dist = cv2.GaussianBlur(np.minimum(dist, 3.0).astype(np.float32), (3, 3), 0)
    gx = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]
    gy = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    wgt = (gx ** 2 + gy ** 2) * (np.hypot(xx - u0, yy - v0) <= radius_px)
    if wgt.sum() < 1e-3:
        return None
    z = (wgt * np.exp(4j * np.arctan2(gy, gx))).sum()
    if abs(z) / wgt.sum() < 0.15:      # no dominant edge direction
        return None
    a = np.angle(z) / 4                 # image angle of an edge normal (mod 90 deg)
    p = cam.on_plane([[u0, v0], [u0 + 5 * math.cos(a), v0 + 5 * math.sin(a)]], centre_xyz[2])
    return math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]) % (math.pi / 2)


def _regions(shape, quads):
    out = {}
    for tray, quad in (quads or {}).items():
        r = np.zeros(shape, np.uint8)
        cv2.fillPoly(r, [np.asarray(quad, np.int32)], 1)
        out[tray] = r.astype(bool)
    return out


def _split_kmeans(xy, emit, max_k=4):
    """Touching same-colour blocks not in a row (offset, L, corner to corner): k-means the top-face points into
    k = 2..max_k clusters and accept the smallest k whose clusters are all block-sized. Returns True if split."""
    pts = np.ascontiguousarray(xy, np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5)
    for k in range(2, max_k + 1):
        if len(pts) < 8 * k:
            break
        _, lab, _ = cv2.kmeans(pts, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        ok = True
        for j in range(k):
            sel = pts[lab == j]
            if len(sel) < 6:
                ok = False
                break
            (_, _), (w, h), _ = cv2.minAreaRect(sel)
            if not (SIDE_M[0] - 0.004 <= min(w, h) and max(w, h) <= SIDE_M[1]):
                ok = False
                break
        if ok:
            for j in range(k):
                emit(lab == j)
            return True
    return False


def _spread(parts, iters=5):
    """Blocks split from one same-colour part: their outer edges are eroded by depth smoothing, which pulls the
    centres together (25-27 mm apart for touching 29.5 mm blocks). Push pairs closer than EDGE_M apart."""
    for _ in range(iters):
        moved = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = parts[i], parts[j]
                d = np.array([b["x"] - a["x"], b["y"] - a["y"]])
                n = float(np.linalg.norm(d))
                if 1e-6 < n < EDGE_M - 0.0005:
                    push = d / n * (EDGE_M - n) / 2
                    a["x"], a["y"] = a["x"] - push[0], a["y"] - push[1]
                    b["x"], b["y"] = b["x"] + push[0], b["y"] + push[1]
                    moved = True
        if not moved:
            break


def _merge_same(blocks, near_m=0.015):
    """One detection per block: detections closer than near_m (two seeds of one blurred top, or one top split into two
    colours; two blocks' centres are a block apart) -> the larger one."""
    out = []
    for b in sorted(blocks, key=lambda b: -b["size_mm"][0] * b["size_mm"][1]):
        if not any(math.hypot(o["x"] - b["x"], o["y"] - b["y"]) < near_m for o in out):
            out.append(b)
    return out


def _block_coloured(hsv, refs):
    """Pixels whose nearest reference colour is within COLOR_TOL (saturated and bright enough): any block colour."""
    px = hsv.astype(np.float32)
    best = np.full(px.shape[:2], np.inf, np.float32)
    which = np.zeros(px.shape[:2], np.int16)
    for i, (rh, rs, rv) in enumerate(refs):
        dh = np.abs(px[..., 0] - rh)
        dh = np.minimum(dh, 180 - dh) / 12.0 * np.minimum(1.0, px[..., 1] / 90.0)
        d = dh ** 2 + ((px[..., 1] - rs) / 90.0) ** 2 + ((px[..., 2] - rv) / 110.0) ** 2
        which = np.where(d < best, i, which)
        best = np.minimum(best, d)
    ok = (best <= COLOR_TOL ** 2) & (px[..., 1] >= MIN_SAT) & (px[..., 2] >= MIN_VAL)
    if RED_MIN_SAT > 0 and len(refs) == len(COLOR_REF):        # refs in COLOR_REF order (detect)
        ok &= ~((which == list(COLOR_REF).index("red")) & (px[..., 1] < RED_MIN_SAT))
    return ok


def _short_side(cam, us, vs, z):
    xy = cam.on_plane(np.stack([us, vs], 1), z)[:, :2].astype(np.float32)
    return min(cv2.minAreaRect(xy)[1]) if len(xy) >= 3 else 0.0


def _grow_by_colour(us, vs, ci, hsv, rel, refs, ignore=None, radius=GROW_PX, v_drop=GROW_V_DROP, min_rel=None):
    """The depth seed (us, vs) of colour index ci joined by the pixels of that colour (nearest reference, within
    COLOR_TOL, saturated and bright enough) within radius pixels that stand above GROW_MIN and are no more than v_drop
    darker than the seed (the side faces the camera sees at an angle are darker than the top); the connected part
    touching the seed."""
    h, w = rel.shape
    u0, u1 = max(int(us.min()) - radius, 0), min(int(us.max()) + radius + 1, w)
    v0, v1 = max(int(vs.min()) - radius, 0), min(int(vs.max()) + radius + 1, h)
    seed = np.zeros((v1 - v0, u1 - u0), np.uint8)
    seed[vs - v0, us - u0] = 1
    near = cv2.dilate(seed, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
    px = hsv[v0:v1, u0:u1].astype(float)
    dh = np.abs(px[..., None, 0] - refs[None, None, :, 0])
    dh = np.minimum(dh, 180 - dh) / 12.0 * np.minimum(1.0, px[..., None, 1] / 90.0)
    d = np.sqrt(dh ** 2 + ((px[..., None, 1] - refs[None, None, :, 1]) / 90.0) ** 2
                + ((px[..., None, 2] - refs[None, None, :, 2]) / 110.0) ** 2)
    same = (d.argmin(-1) == ci) & (d[..., ci] <= COLOR_TOL) & (px[..., 1] >= MIN_SAT) & (px[..., 2] >= MIN_VAL)
    ok = near & same & (np.nan_to_num(rel[v0:v1, u0:u1], nan=0.0) > (GROW_MIN if min_rel is None else min_rel))
    if v_drop is not None:
        ok &= px[..., 2] >= float(np.median(hsv[vs, us, 2])) - v_drop
    if ignore is not None:
        ok &= ~ignore[v0:v1, u0:u1]
    _, lab = cv2.connectedComponents((ok | (seed > 0)).astype(np.uint8))
    keep = np.isin(lab, np.unique(lab[seed > 0])) & (lab > 0)
    gv, gu = np.nonzero(keep)
    return gu + u0, gv + v0


def table_scale(depth_m, cam, quads=None, step=4, band=0.01):
    """The factor that puts the bare table (outside the trays) on MOUNT_TABLE_Z: the D455 depth drifts by a few %
    over hours (12/01: the table read 17 mm short at 17:15 and 21 mm long at 20:20 while the image, ArUco markers to
    the pixel, showed the camera had not moved; uncompensated warm-up / temperature). Per pixel the depth the table
    plane would have along that ray over the measured one; the table is the dominant ratio (median within band of the
    first median); 1.0 when too little table is seen."""
    h, w = depth_m.shape[:2]
    vv, uu = np.mgrid[0:h:step, 0:w:step]
    d = depth_m[::step, ::step].ravel().astype(np.float64)
    rays = cam.rays(np.stack([uu.ravel(), vv.ravel()], 1))
    expect = (MOUNT_TABLE_Z - cam.t[2]) / rays[:, 2]
    ok = (d > 0.15) & (expect > 0)
    if quads:
        inside = np.zeros((h, w), np.uint8)
        for q in quads.values():
            cv2.fillPoly(inside, [np.asarray(q, np.int32)], 1)
        ok &= inside[::step, ::step].ravel() == 0
    ratio = expect[ok] / d[ok]
    if ratio.size < 500:
        return 1.0
    m = float(np.median(ratio))
    near = ratio[np.abs(ratio - m) < band]
    k = float(np.median(near)) if near.size > 300 else m
    return k if 0.9 < k < 1.1 else 1.0


def correct_depth(depth_m, cam, quads=None):
    """(depth scaled so the table lies on MOUNT_TABLE_Z, the factor): heights and the positions cast from them stop
    following the D455's depth drift (table_scale)."""
    k = table_scale(depth_m, cam, quads)
    return (depth_m * np.float32(k) if k != 1.0 else depth_m), k


def detect(bgr, depth_m, cam: Camera, quads=None, ignore=None):
    """Blocks in one aligned colour / depth frame (depth_m: metres per colour pixel, 0 = none).
    Returns (blocks, rejected, info); block x / y / z_top in metres (mount frame), yaw in rad mod 90 deg.
    ignore: pixels left out (bool image; the plush toy, agentic_sim.real_plush.scene)."""
    depth_m, scale = correct_depth(depth_m, cam, quads)
    H = cam.height_map(depth_m)
    regions = _regions(bgr.shape[:2], quads)
    trays = np.zeros(bgr.shape[:2], bool)
    for r in regions.values():
        trays |= r
    table = H[(~trays) & (np.abs(H) < 0.02)]
    table_z = float(np.median(table)) if table.size > 500 else 0.0
    rel = H - table_z
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    bgr_f = bgr.astype(np.float32)
    names = list(COLOR_REF)
    refs = np.array([COLOR_REF[c] for c in names], float)
    z = np.nan_to_num(rel, nan=0.0)
    # seeds: above both rims, or lower but of a block colour inside a tray (the rims and tray floors are not block
    # colours; the orange competition arm is: its jaw tips at park hang over the beige tray 20-45 mm up, next to
    # its taller body; 12/01 evening a blurred top peaked at 28.6 mm)
    tall = cv2.dilate((z > LOW_SEED_CLEAR_M).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    low = (z > SEED_LOW) & trays & _block_coloured(hsv, refs)    # a part touching something taller: see by_tall
    cand = ((z > TOP_MIN) | low) & (z < TOP_MAX)
    if ignore is not None:
        cand &= ~ignore
    cand = cand.astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(cand)
    blocks, rejected = [], []

    def add(us, vs, top, name, dist, med, split=True):
        uv = np.stack([us, vs], 1)
        xy = cam.on_plane(uv, top + table_z)[:, :2].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
        long_, short = max(w, h), min(w, h)
        k = int(round(long_ / EDGE_M)) if SIDE_M[0] <= short <= SIDE_M[1] else 1
        if k >= 2 and abs(long_ - k * EDGE_M) < 0.012:      # same-colour blocks touching in a row: split evenly
            axis = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]) if w >= h else \
                np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
            proj = (xy - [cx, cy]) @ axis
            edges = np.linspace(proj.min(), proj.max() + 1e-9, k + 1)
            n0 = len(blocks)
            for j in range(k):
                sel = (proj >= edges[j]) & (proj < edges[j + 1])
                if sel.sum() >= 6:
                    add(us[sel], vs[sel], top, name, dist, med, split=False)
            _spread(blocks[n0:])
            return
        smeared = SIDE_M[0] <= short <= SIDE_M[1] < long_ <= SPLIT_M   # one block whose side face joins the top
        if not (SIDE_M[0] <= short and long_ <= SIDE_M[1]) and not smeared:
            if short < 0.012:          # rim slivers and edges: not worth listing
                return
            n0 = len(blocks)
            if split and long_ > SPLIT_M and \
                    _split_kmeans(xy, lambda sel: add(us[sel], vs[sel], top, name, dist, med, split=False)):
                _spread(blocks[n0:])
                return                 # blocks touching at an offset / corner: one cluster per block
            rejected.append({"color": name, "pixel": [float(np.mean(us)), float(np.mean(vs))],
                             "why": f"size {w * 1000:.0f}x{h * 1000:.0f} mm"})
            return
        u0, v0 = cam.project([[cx, cy, top + table_z]])[0]
        if name == "unknown":        # block-sized but not a block colour: shown as rejected, never selectable
            rejected.append({"color": "unknown", "pixel": [float(u0), float(v0)],
                             "why": f"colour HSV {[int(x) for x in med]}"})
            return
        yaw_e = edge_yaw(bgr_f, cam, [cx, cy, top + table_z], med)
        yaw = yaw_e if yaw_e is not None else math.radians(ang) % (math.pi / 2)
        tray = next((t for t, r in regions.items() if r[min(max(int(v0), 0), r.shape[0] - 1),
                                                        min(max(int(u0), 0), r.shape[1] - 1)]), None)
        blocks.append({"color": name, "color_distance": round(dist, 2), "hsv": [int(x) for x in med],
                       "x": float(cx), "y": float(cy), "z_top": top + MOUNT_TABLE_Z, "height_mm": round(top * 1000, 1),
                       "yaw": yaw, "yaw_source": "edges" if yaw_e is not None else "rectangle", "size_mm": [round(w * 1000, 1), round(h * 1000, 1)],
                       "pixel": [float(u0), float(v0)], "tray": tray, "source": "depth"})

    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_PX:
            continue
        vs, us = np.nonzero(labels == i)
        by_tall = bool(tall[vs, us].any())   # touching something taller (a gripper): depth above TOP_MIN only, no growth
        if by_tall:
            hi = np.nan_to_num(rel[vs, us], nan=0.0) > TOP_MIN
            vs, us = vs[hi], us[hi]
            if len(us) < MIN_PX:
                continue
        z = rel[vs, us]
        top = float(np.nanpercentile(z, 90))
        keep = z > top - TOP_BAND
        us, vs = us[keep], vs[keep]
        if len(us) < 8:
            rejected.append({"color": "?", "pixel": [float(c) for c in cents[i]], "why": "few top pixels"})
            continue
        px = hsv[vs, us].astype(float)
        dh = np.abs(px[:, None, 0] - refs[None, :, 0])
        dh = np.minimum(dh, 180 - dh) / 12.0 * np.minimum(1.0, px[:, None, 1] / 90.0)
        dd = dh ** 2 + ((px[:, None, 1] - refs[None, :, 1]) / 90.0) ** 2 + ((px[:, None, 2] - refs[None, :, 2]) / 110.0) ** 2
        cls = dd.argmin(1)
        for c in np.unique(cls):            # touching blocks of different colours: one part per colour
            sel = cls == c
            if sel.sum() < 12:
                continue
            part = np.zeros(hsv.shape[:2], np.uint8)
            part[vs[sel], us[sel]] = 1
            part = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            m, lab, st, _ = cv2.connectedComponentsWithStats(part)
            for j in range(1, m):
                if st[j, cv2.CC_STAT_AREA] < 12:
                    continue
                pv, pu = np.nonzero(lab == j)
                med = np.median(hsv[pv, pu], 0)
                name, dist = classify(med)
                if name != "unknown" and not by_tall:
                    gu, gv = _grow_by_colour(pu, pv, names.index(name), hsv, rel, refs, ignore)
                    if _short_side(cam, gu, gv, top + table_z) < GROW_RETRY_SIDE:   # a depth cone: grow lower
                        gu, gv = _grow_by_colour(pu, pv, names.index(name), hsv, rel, refs, ignore,
                                                 min_rel=GROW_MIN_LOW)
                    pu, pv = gu, gv
                add(pu, pv, top, name, dist, med)
    blocks = _merge_same(blocks)
    blocks.sort(key=lambda b: (b["tray"] or "~", -b["x"], -b["y"]))
    high = trays & (np.nan_to_num(rel, nan=0.0) > OVER_M)
    if ignore is not None:
        high &= ~ignore
    over = int(np.count_nonzero(high))  # a hand / arm above the trays
    where = None
    if over > OVER_PX:   # 12/04 (Thor: a plush fallen on the beige tray's near corner read as a hand, the arm waited
        # with no hint): where the high pixels are, so the operator knows what to move
        vv, uu = np.nonzero(high)
        u, v = float(np.median(uu)), float(np.median(vv))
        xy = cam.on_plane(np.array([[u, v]]), 0.0)[0][:2]
        tray = max(regions, key=lambda t: int(np.count_nonzero(high & regions[t])), default=None)
        where = {"tray": tray, "xy": [round(float(xy[0]), 3), round(float(xy[1]), 3)],
                 "height_mm": round(float(np.nanpercentile(rel[high], 90)) * 1000), "pixel": [round(u), round(v)]}
    return blocks, rejected, {"table_z_mm": round(table_z * 1000, 1), "depth_scale": round(scale, 4), "over_trays_px": over,
                              "occluded": over > OVER_PX, "over_where": where}


def corners(block):
    c, s = math.cos(block["yaw"]), math.sin(block["yaw"])
    h = EDGE_M / 2
    return np.array([[block["x"] + c * a - s * b, block["y"] + s * a + c * b, block["z_top"]]
                     for a, b in ((h, h), (-h, h), (-h, -h), (h, -h))])


def slot_square(xy, yaw, z=EDGE_M):
    """Corners of a block footprint centred at xy (mount m) turned by yaw, at height z (default: a block's top)."""
    return corners({"x": float(xy[0]), "y": float(xy[1]), "yaw": float(yaw), "z_top": z})


def draw(bgr, cam: Camera, blocks, *, selected=None, quads=None, rejected=(), arm=None, lines=(), slots=(),
         next_slot=None, zone=None):
    """slots: [(xy, yaw)] placement squares (beige); next_slot: index of the next one (highlighted), None = all done."""
    img = bgr.copy()
    for quad in (quads or {}).values():
        cv2.polylines(img, [np.asarray(quad, np.int32)], True, (90, 200, 90), 1)
    if zone:   # safe grasp zone: outer limit per direction and the inner radius, on the table
        phis = np.radians(np.arange(zone["phi_deg"][0], zone["phi_deg"][-1] + 0.1, 2.0))
        r_out = np.interp(np.degrees(phis), zone["phi_deg"], zone["r_safe_m"])
        for r in (r_out, np.full_like(phis, zone["r_min_m"])):
            arc = cam.project(np.stack([r * np.cos(phis), r * np.sin(phis), np.zeros_like(phis)], 1))
            ok = (arc[:, 0] > -50) & (arc[:, 0] < img.shape[1] + 50) & (arc[:, 1] > -50) & (arc[:, 1] < img.shape[0] + 50)
            cv2.polylines(img, [arc[ok].astype(np.int32)], False, (0, 140, 255), 1, cv2.LINE_AA)
    for k, (xy, yaw) in enumerate(slots):
        poly = cam.project(slot_square(xy, yaw)).astype(np.int32)
        nxt = k == next_slot
        done = next_slot is not None and k < next_slot or next_slot is None
        col = (255, 255, 255) if nxt else (80, 80, 80) if done else (190, 190, 190)   # white = next, grey = later / done
        cv2.polylines(img, [poly], True, col, 2 if nxt else 1, cv2.LINE_AA)
        c = poly.mean(0).astype(int)
        cv2.putText(img, f"P{k + 1}", (int(c[0]) - 8, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    o = cam.project([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]])
    cv2.arrowedLine(img, tuple(o[0].astype(int)), tuple(o[1].astype(int)), (0, 0, 255), 2, tipLength=0.15)
    cv2.arrowedLine(img, tuple(o[0].astype(int)), tuple(o[2].astype(int)), (0, 255, 0), 2, tipLength=0.15)
    cv2.putText(img, "+X", tuple(o[1].astype(int) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.putText(img, "+Y", tuple(o[2].astype(int) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    for r in rejected:
        cv2.drawMarker(img, tuple(int(c) for c in r["pixel"]), (128, 128, 128), cv2.MARKER_TILTED_CROSS, 8, 1)
    rows = []
    for k, b in enumerate(blocks, 1):
        poly = cam.project(corners(b)).astype(np.int32)
        col = LABEL.get(b["color"], (128, 128, 128))
        cv2.polylines(img, [poly], True, (255, 255, 255) if k == selected else col, 3 if k == selected else 2)
        c = poly.mean(0).astype(int)
        if b.get("reach") is False:   # outside the safe grasp zone
            cv2.drawMarker(img, (int(c[0]), int(c[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 22, 2)
        cv2.putText(img, str(k), (int(c[0]) - 4, int(c[1]) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, str(k), (int(c[0]) - 4, int(c[1]) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        turn = f" wrist{math.degrees(b['turn']):+.0f}" if "turn" in b else ""
        out = "  OUT" if b.get("reach") is False else ""
        rows.append((f"{k} {b['color']}{'?' if b.get('color_distance', 0) > 0.6 else ''}  x{b['x'] * 1000:.0f} "
                     f"y{b['y'] * 1000:.0f}  yaw{math.degrees(b['yaw']):.0f}{turn}{out}", col))
    lines = list(lines)
    y0 = 18 + 16 * len(lines)
    if rows:
        cv2.rectangle(img, (4, y0 - 13), (250, y0 + 16 * len(rows) - 10), (0, 0, 0), -1)
    for j, (s, col) in enumerate(rows):
        cv2.putText(img, s, (8, y0 + 16 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
    if arm is not None:
        p = cam.project([arm])[0]
        cv2.drawMarker(img, tuple(p.astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    for j, s in enumerate(lines):
        cv2.putText(img, s, (8, 18 + 16 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, s, (8, 18 + 16 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


DEPTH_FAR_M = 1.0          # the table is ~0.6 m from the camera: nothing around the trays reads farther
DEPTH_FAR_MAX = 0.01       # share of far pixels around the trays above which the depth image is broken
DEPTH_AROUND_PX = 80       # around the trays: their quads grown by this much


def depth_far_share(depth_m, quads, grow_px=DEPTH_AROUND_PX) -> float:
    """Share of the depth pixels on and around the trays that read farther than DEPTH_FAR_M. 12/11 lab: from one
    look to the next the D455 depth went bad (a D455 on USB 2.1 with a flaky cable) and stayed so until the camera
    was plugged in again: blocky patches read 1-40 m, the trays and the plush in the beige tray gone (0 of 14 looks
    found it, 49 of 49 before), while the colour image looked fine. 1248 good looks that day: 0.0000; broken:
    0.042-0.85."""
    m = np.zeros(depth_m.shape[:2], np.uint8)
    for q in (quads or {}).values():
        cv2.fillPoly(m, [np.asarray(q, np.int32)], 1)
    if not m.any():
        return 0.0
    m = cv2.dilate(m, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8)).astype(bool)
    return float((depth_m[m] > DEPTH_FAR_M).mean())


def open_aligned(serial: str, width=640, height=480, fps=30):
    """Context-free D455 opener: returns (read, intrinsics, stop). read() -> (bgr, depth_m aligned to colour)."""
    import pyrealsense2 as rs

    from agentic_sim.real_hardware import start_realsense

    def enable(cfg):
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    pipe, prof = start_realsense(serial, enable)   # resets a D455 whose colour stream stopped (11/27)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)
    spatial, temporal, holes = rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter()

    def read():
        fs = align.process(pipe.wait_for_frames(1000))
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        d = holes.process(temporal.process(spatial.process(d)))
        return np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).astype(np.float32) * scale

    return read, {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy, "width": intr.width,
                  "height": intr.height}, pipe.stop
