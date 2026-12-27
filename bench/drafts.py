"""Coarse layout drafts: ONE drawing rule for training scenes, E3 scenes and photos (map_design.md section 6).

A draft is drawn from a spec, never from the target's masks:
  arm : {"pts": [shoulder, elbow, wrist], "hand": [x, y] (far end of the hand), "unit": px}
        unit = the length the upper arm would have in the image if it were seen side on. All widths are fixed shares
        of it (WIDTHS), so a foreshortened arm keeps its thickness and the target's exact width never enters.
  obj : {"kind", "at": [x, y] (the grip), "angle": degrees clockwise (0 = upright), "fore": 0..1 length along the
        axis relative to side on, "side": 0..1 width relative to face on, "flip": bool}
        The shape is the E1y silhouette of that kind (e1y_maps.KINDS) at the kind's real size (REAL_SIZE).
For renders the spec comes from the posed rig (--dump). For photos it is written by hand, as in E1y.

    # Blender 5.2 / `bpy` wheel: pose each E3 scene as e3_map.py --truth does, on a temporary copy
    python bench/drafts.py --dump [--ids e3_003 ...]     # runs/e3/drafts/specs/<id>.json + .npz (old arm masks)
    # CPU
    python bench/drafts.py --sheets                      # runs/e3/drafts: contact sheets + audit.json
    python bench/drafts.py --photos T-alps3-wine T-spb3-football   # the same rule on E1 photos
    python bench/drafts.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

E3 = Path("runs/e3")
OUT = E3 / "drafts"
MAP_YELLOW = (240, 200, 0)
UPPER_ARM_M = 0.267                 # MPFB upper arm; the metre scale for REAL_SIZE (unit px = UPPER_ARM_M metres)

# ---------------------------------------------------------------- the rule ---
# Shares of `unit`. Medians: E3 renders 0.42 / 0.36 / 0.21, the 20 E1y photo arms 0.40 / 0.34 / 0.24.
WIDTHS = {"shoulder": 0.42, "elbow": 0.35, "wrist": 0.23, "hand": 0.30}
HAND_LEN = 0.34                     # wrist -> far end of a closed hand
# kind -> (metres per template unit, template options)
REAL_SIZE = {"umbrella": (0.85, {"shaft": 0.72}), "flag": (0.65, {"cloth_w": 0.5, "cloth_h": 0.31}),
             "candle": (0.2, {}), "microphone": (0.27, {}), "bottle": (0.22, {}),
             "balloon": (0.4, {"string": 1.5}), "ball": (0.22, {}), "book": (0.22, {}), "mug": (0.11, {}),
             # photo objects: usual real sizes, no render counterpart
             "wineglass": (0.15, {}), "teacup": (0.11, {}), "guitar": (0.42, {}), "amfootball": (0.28, {}),
             "helmet": (0.28, {}), "trophy": (0.25, {}), "scroll": (0.30, {}), "bouquet": (0.30, {}),
             "lantern": (0.30, {}), "camera": (0.14, {}), "camera_front": (0.14, {}), "icecream": (0.12, {}),
             "branch": (0.50, {}), "basket": (0.40, {})}
ALIAS = {"microphone": "mic"}
OLD_CLOSE, OLD_GROW, CLEAR = 0.12, 0.05, 0.08   # yellow: gaps closed, growth, gap kept to the draft (shares of unit)
OLD_MIN = 0.03                      # smallest yellow patch kept (share of unit squared)
ALLOW_UNIT, ALLOW_SIZE = 0.08, 0.08  # extra margin of R around the draft object and hand: + unit, + object length
MIN_SEEN = 0.5                      # at least this share of the object stays visible beside the hand and arm
BOOK_SKEW = 0.7                     # below this sine between its projected edges, a book counts as edge-on
MIN_FORE, MIN_SIDE = 0.35, 0.3      # an axis pointing at the camera still gets a readable object
JITTER = {"joint": 0.05, "width_all": 0.15, "width_each": 0.08, "size": 0.15, "aspect": 0.10, "angle": 5.0}


# FROZEN 2026-12-22, and again 2026-12-23 after two fixes (the user): edge-on books, OLD_MIN 0.05 -> 0.03.
# rule_sha() covers the code and constants that turn a posed rig into a spec and a spec into a map; the self-test fails
# if any of it changes. A change needs the user's decision, new sheets and a new pilot.
RULE_SHA = "aa198ceb57eb8f15"


def rule_sha():
    import hashlib  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    import e1_inpaint as E1  # noqa: PLC0415
    import e1y_maps as Y  # noqa: PLC0415
    fns = [make_spec, book_pose, draft, allowance, region, draft_maps, E1.disk_dilate, E1.layout_map, E1.dilation_radius, Y.ell, Y.rect, Y.seg,
           Y.chain, Y.ring, Y.wave, Y.place, Y.raster, Y.arm_polys] + [Y.KINDS[k] for k in sorted(Y.KINDS)]
    const = [MAP_YELLOW, UPPER_ARM_M, WIDTHS, HAND_LEN, REAL_SIZE, ALIAS, MIN_SEEN, MIN_FORE, MIN_SIDE, OLD_MIN, OLD_CLOSE, BOOK_SKEW,
             OLD_GROW, CLEAR, ALLOW_UNIT, ALLOW_SIZE, JITTER, E1.D_FRAC, E1.MAP_GREY, E1.MAP_OBJ, E1.MAP_ARM, Y.UNIT_N]
    src = "\n".join(inspect.getsource(f) for f in fns) + json.dumps(const, sort_keys=True)
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def draft(spec, shape, seed=None):
    """(new, obj) bool masks. seed None: no perturbation (photos, whose specs are hand-made already)."""
    from e1y_maps import KINDS, arm_polys, place, raster  # noqa: PLC0415
    rng = random.Random(f"draft-{seed}") if seed is not None else None
    g = (lambda s: max(-2.0, min(2.0, rng.gauss(0, 1))) * s) if rng else (lambda s: 0.0)
    u = (lambda s: rng.uniform(1 - s, 1 + s)) if rng else (lambda s: 1.0)
    a, o = spec["arm"], spec["obj"]
    unit = float(a["unit"])
    move = lambda p, s: [p[0] + g(s * unit), p[1] + g(s * unit)]  # noqa: E731
    S, E = move(a["pts"][0], JITTER["joint"] * 0.6), move(a["pts"][1], JITTER["joint"])
    dw = move([0.0, 0.0], JITTER["joint"])                        # wrist, hand and object move together
    W, H = [a["pts"][2][i] + dw[i] for i in (0, 1)], [a["hand"][i] + dw[i] for i in (0, 1)]
    wall = u(JITTER["width_all"])
    w = {k: v * unit * wall * u(JITTER["width_each"]) for k, v in WIDTHS.items()}
    new = raster(arm_polys({"pts": [S, E, W], "w": [w["shoulder"], w["elbow"], w["wrist"]], "hand": H,
                            "hw": w["hand"], "thumb": 0}), shape)
    metres, opt = REAL_SIZE[o["kind"]]
    size = metres * unit / UPPER_ARM_M * u(JITTER["size"])
    sx = max(MIN_SIDE, o.get("side", 1.0)) * u(JITTER["aspect"])
    sy = max(MIN_FORE, o.get("fore", 1.0))
    polys = [[(x * sx, y * sy) for x, y in p] for p in KINDS[ALIAS.get(o["kind"], o["kind"])](opt)]
    if o["kind"] == "umbrella":         # seen from below or above, the canopy opens into an ellipse
        from e1y_maps import ell  # noqa: PLC0415
        hw = 0.62 * sx
        polys.append(ell(0, -opt["shaft"] * sy, hw, hw * math.sqrt(max(0.0, 1 - o.get("fore", 1.0) ** 2))))
    at, ang = [o["at"][i] + dw[i] for i in (0, 1)], o["angle"] + g(JITTER["angle"])
    obj = raster(place(polys, at, size, ang, o.get("flip", False)), shape)
    # the object is held: slide it to the hand if they do not touch, then out sideways if the arm hides most of it
    disk = lambda f: raster([[(H[0] + w["hand"] * f * math.cos(t), H[1] + w["hand"] * f * math.sin(t))  # noqa: E731
                              for t in np.linspace(0, 2 * math.pi, 24)]], shape)
    grip, reach = disk(0.35), disk(0.62)
    at_ = lambda p: raster(place(polys, p, size, ang, o.get("flip", False)), shape)  # noqa: E731
    start = at
    for k in range(1, 21):
        if not grip.any() or not obj.any() or (obj & grip).any():
            break
        at = [start[n] + (H[n] - start[n]) * k / 20 for n in (0, 1)]
        obj = at_(at)
    fx, fy = H[0] - W[0], H[1] - W[1]
    L = math.hypot(fx, fy) or 1.0
    n = (-fy / L, fx / L)                                          # across the hand, towards the object's own side
    sg = 1 if (at[0] - H[0]) * n[0] + (at[1] - H[1]) * n[1] >= 0 else -1
    for _ in range(25):
        if not obj.any() or (obj & ~new).sum() >= MIN_SEEN * obj.sum():
            break
        nxt = [at[0] + sg * n[0] * 0.03 * unit, at[1] + sg * n[1] * 0.03 * unit]
        cand = at_(nxt)
        if grip.any() and not (cand & reach).any():
            break
        at, obj = nxt, cand
    return new, obj


def allowance(obj, unit):
    """Extra margin (px) around the draft object and hand: an object may sit, lean and measure differently from its
    draft. The same in training and at test time, so the grey does not point at the true position."""
    ys, xs = np.nonzero(obj)
    size = math.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1) if len(ys) else 0.0
    return int(round(ALLOW_UNIT * unit + ALLOW_SIZE * min(size, 3 * unit)))


def region(old, new, obj, d, unit, changed=None, extra=None):
    """(R, R_draft, missed). changed: true changed pixels, training only (map_design.md "Build R from the draft")."""
    from e1_inpaint import disk_dilate  # noqa: PLC0415
    z = np.zeros(old.shape, bool)
    base = disk_dilate(old | new | obj | (z if extra is None else extra), d)
    if obj.any():
        base |= disk_dilate(obj, d + allowance(obj, unit))
    missed = z if changed is None else changed & ~base
    return (base | disk_dilate(missed, d) if missed.any() else base), base, missed


def draft_maps(src, R, new, obj, old_visible, unit, protected=None, seed=None):
    """(grey map, yellow map, yellow mask). Grey = e1_inpaint.layout_map, unchanged. Yellow = the visible old arm,
    made as coarse as a hand-drawn photo mask (finger gaps closed, slightly grown), kept CLEAR of the draft."""
    from e1_inpaint import disk_dilate, layout_map  # noqa: PLC0415
    grey = layout_map(src, R, {"obj": obj, "new": new})
    k = random.Random(f"old-{seed}").uniform(0.5, 1.5) if seed is not None else 1.0
    y = np.zeros(R.shape, bool)
    if old_visible.any():
        c = max(1, round(OLD_CLOSE * unit))
        pad = np.pad(old_visible, c + 1)
        closed = ~disk_dilate(~disk_dilate(pad, c), c)[c + 1:-c - 1, c + 1:-c - 1]
        grown = disk_dilate(closed | old_visible, max(1, round(OLD_GROW * unit * k)))
        y = grown & R & ~disk_dilate(new | obj, max(1, round(CLEAR * unit)))
        from scipy import ndimage  # noqa: PLC0415
        lab, m = ndimage.label(y)                        # drop scraps left around the new shoulder
        area = np.bincount(lab.ravel())[1:]
        for c in range(m):
            if area[c] < max(0.15 * area.max(), OLD_MIN * unit * unit):
                y[lab == c + 1] = False
    if protected is not None:
        y &= ~protected
    yel = grey.copy()
    yel[y] = MAP_YELLOW
    return grey, yel, y


# ---------------------------------------------------------------- specs from the posed rig (Blender) ---
def book_pose(va, vs):
    """(angle, fore, side) of an edge-on book. va, vs: its height and width directions in the image (x right, y down),
    as shares of their length face on. Seen edge-on both point the same way, so the drawn height and width are the
    principal axes of the projected face, not va and vs themselves. None if the book is not edge-on."""
    va, vs = np.asarray(va, float), np.asarray(vs, float)
    na, ns = np.linalg.norm(va), np.linalg.norm(vs)
    if min(na, ns) > 1e-6 and abs(va[0] * vs[1] - va[1] * vs[0]) / (na * ns) >= BOOK_SKEW:
        return None
    h, w = 1.0, 0.72                                             # e1y_maps.k_book
    U, sv, _ = np.linalg.svd(np.stack([vs * w, va * h], 1))
    m = U[:, 0] if U[1, 0] < 0 else -U[:, 0]                     # up in the image
    return math.atan2(m[0], -m[1]), min(1.0, sv[0] / h), min(1.0, sv[1] / w)


def make_spec(cam, scene, dg, root, kind, S, J3, J2, camera):
    """The draft's spec from a posed rig: root = the prop root's world matrix, J3 / J2 = the target person's joints in
    the world / in the image (e1b_gen.joint_dump), camera = that dump's camera record."""
    from e0_render import project  # noqa: PLC0415
    c = np.array(root.translation)
    ax = {k: np.array(root.to_3x3().col[i]) for i, k in enumerate("xyz")}
    ax = {k: v / np.linalg.norm(v) for k, v in ax.items()}
    wrist, hend = np.array(J3[f"wrist_{S}"]), np.array(J3[f"hand_end_{S}"])
    hdir = (hend - wrist) / np.linalg.norm(hend - wrist)
    e = 0.02
    side_ax = ax["y"] if kind == "book" else ax["x"]      # a book's face is y-z; flag cloth / mug handle on +x
    pts = np.array([c, c + e * ax["z"], c + e * side_ax, wrist + hdir * HAND_LEN * UPPER_ARM_M,
                    J3[f"shoulder_{S}"]])
    px, z = project(cam, scene, dg, pts)
    f = camera["lens_mm"] / camera["sensor_mm"] * max(camera["res"])
    unit, ppm = f * UPPER_ARM_M / float(z[4]), f / float(z[0])
    va, vs = px[1] - px[0], px[2] - px[0]
    ang = math.atan2(va[0], -va[1])
    right = np.array([math.cos(ang), math.sin(ang)])
    j2 = lambda n: [round(float(v), 1) for v in J2[f"{n}_{S}"]]  # noqa: E731
    r1 = lambda p: [round(float(v), 1) for v in p]  # noqa: E731
    share = lambda v: round(float(min(1, np.linalg.norm(v) / (e * ppm))), 3)  # noqa: E731
    fore, side = share(va), share(vs) if kind in ("flag", "book") else 1.0
    flat = book_pose(va / (e * ppm), vs / (e * ppm)) if kind == "book" else None
    if flat:
        ang, fore, side = flat[0], round(float(flat[1]), 3), round(float(flat[2]), 3)
    return {"arm": {"pts": [j2("shoulder"), j2("elbow"), j2("wrist")], "hand": r1(px[3]), "unit": round(unit, 1)},
            "obj": {"kind": kind, "at": r1(px[0]), "angle": round(math.degrees(ang), 1), "fore": fore,
                    "side": side, "flip": bool(float(vs @ right) < 0)}}


def dump_one(sdir: Path, tmp: Path, out: Path):
    import shutil  # noqa: PLC0415

    import bpy  # noqa: PLC0415
    import e3_map as M  # noqa: PLC0415
    from e0_render import amodal_masks  # noqa: PLC0415
    sc = json.loads((sdir / "scene.json").read_text())
    sl = json.loads((sdir / "slots.json").read_text())
    S, pid = sc["arm"], sc["target"]
    P = sc["persons"][pid]
    t = tmp / sdir.name                                   # build_one writes R_/map_ files: never into the scene
    t.mkdir(parents=True, exist_ok=True)
    for f in ("scene.json", "slots.json", "source.png", "scene.blend"):
        shutil.copy(sdir / f, t / f)
    # old arm, amodal, from the saved BEFORE state
    bpy.ops.wm.open_mainfile(filepath=str(t / "scene.blend"))
    objs = [(bpy.data.objects[n], {int(k): v for k, v in m.items()}) for n, m in sl["objects"].items()]
    ms = amodal_masks([(ob, m) for ob, m in objs if not ob.hide_render], bpy.context.scene.camera, bpy.context.scene,
                      bpy.context.evaluated_depsgraph_get())
    parts = tuple(f"{p}_{S}" for p in ("hand", "forearm", "upper_arm"))
    old = np.zeros(next(iter(ms.values())).shape, bool)
    for k, m in ms.items():
        if k.startswith(f"{sl['insts'][pid]}.") and k.split(".")[-1] in parts:
            old |= m
    # after state: the truth check's own posing path
    J3 = P["joints_after"]
    _, new, obj = M.build_one(t, pid, S, sc["object"], J3[f"elbow_{S}"], J3[f"wrist_{S}"], "D")
    truth = np.load(sdir / "after_masks.npz")
    scene = bpy.context.scene
    spec = make_spec(scene.camera, scene, bpy.context.evaluated_depsgraph_get(),
                     bpy.data.objects[sl["prop_root"]].matrix_world, sc["object"], S, J3, P["joints_2d_after"], sc["camera"])
    spec = {"id": sc["id"], "repose": sc["repose"], "res": sc["res"], **spec,
            "check": {"iou_arm": round(M.iou(new, truth["arm"]), 4), "iou_obj": round(M.iou(obj, truth["obj"]), 4)}}
    (out / f"{sc['id']}.json").write_text(json.dumps(spec, indent=1))
    np.savez_compressed(out / f"{sc['id']}.npz", old=old)
    (t / "scene.blend").unlink()
    return spec


def dump(a):
    import tempfile  # noqa: PLC0415

    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    out = (OUT / "specs").resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = (E3 / "scenes").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for i in a.ids or json.loads((E3 / "cases.json").read_text())["ids"]:
            print(json.dumps(dump_one(root / i, Path(tmp), out)))


# ---------------------------------------------------------------- E3 sheets + audit (CPU) ---
def visible(sdir, sc, others=False, parts=("hand", "forearm", "upper_arm")):
    """Visible source pixels of the target's arm (or some of its parts), or (others) of every other person."""
    from PIL import Image  # noqa: PLC0415
    g = json.loads((sdir / "graph_before.json").read_text())
    idm = np.asarray(Image.open(sdir / "graph_before_id.png").convert("RGB")).astype(int)
    inst = sc["persons"][sc["target"]]["inst"]
    cols = [p["colour"] for p in g["parts"] if (p["instance"].startswith("char_") and p["instance"] != inst if others else
            p["instance"] == inst and p["part"] in parts and p["side"] == sc["arm"])]
    out = np.zeros(idm.shape[:2], bool)
    vals, inv = np.unique(idm.reshape(-1, 3) @ np.array([65536, 256, 1]), return_inverse=True)     # each colour once
    if cols:
        rgb = np.stack([vals >> 16, (vals >> 8) & 255, vals & 255], 1)
        hit = (np.abs(rgb[:, None] - np.array(cols)[None]).max(-1) <= 3).any(1)
        out = hit[inv].reshape(out.shape)
    return out


def e3_case(i, seed):
    """Everything the sheet and the audit need for one E3 scene."""
    from PIL import Image  # noqa: PLC0415

    import e1b_gen as G  # noqa: PLC0415
    from e1_inpaint import dilation_radius, disk_dilate, layout_map  # noqa: PLC0415
    d = E3 / "scenes" / i
    sc, spec = json.loads((d / "scene.json").read_text()), json.loads((OUT / "specs" / f"{i}.json").read_text())
    im = lambda f: np.asarray(Image.open(d / f).convert("RGB"))  # noqa: E731
    src, tgt = im("source.png"), im("target.png")
    old, t = np.load(OUT / "specs" / f"{i}.npz")["old"], np.load(d / "after_masks.npz")
    rad = dilation_radius(old.shape[1], old.shape[0])
    vis = visible(d, sc) if sc["repose"] else visible(d, sc, parts=("hand",))
    R_O = np.asarray(Image.open(d / "R_O.png").convert("L")) > 127
    exact = layout_map(src, R_O, {"obj": t["obj"], "new": t["arm"]})
    changed = t["arm"] | t["obj"] | (G.shading_change(src, tgt) & ~disk_dilate(t["arm"] | t["obj"] | old, rad))
    return audit({"id": i, "object": sc["object"], "repose": sc["repose"],
                  "pose": f"{sc['pose_before']}->{sc['pose_after']}"}, spec, src, tgt, old, vis,
                 visible(d, sc, others=True), t["arm"], t["obj"], changed, R_O, exact, seed)


def audit(head, spec, src, tgt, old, vis, protected, t_arm, t_obj, changed, R_exact, exact, seed):
    """Draw one scene's draft and measure it against the truth. vis: the visible old pixels that leave (the whole arm
    if it moves, the open hand if it stays); changed: true changed pixels, cast shadows included."""
    from e1_inpaint import dilation_radius  # noqa: PLC0415
    H, W = old.shape
    unit, key = spec["arm"]["unit"], None if seed is None else f"{seed}-{head['id']}"
    new, obj = draft(spec, (H, W), key)
    truth = t_arm | t_obj
    R, base, missed = region(old, new, obj, dilation_radius(W, H), unit, changed=changed | truth)
    grey, yel, y = draft_maps(src, R, new, obj, vis, unit, protected, key)
    n = lambda m: int(m.sum())  # noqa: E731
    iou = lambda p, q: round(n(p & q) / max(1, n(p | q)), 3)  # noqa: E731
    rec = {**head, "iou_arm": iou(new, t_arm), "iou_obj": iou(obj, t_obj),
           "missed_geometry": round(n(truth & ~base) / max(1, n(truth)), 4), "missed_other_px": n(missed & ~truth),
           "corrected_by": ("geometry" if (truth & ~base).any() else "other" if missed.any() else None),
           "correction_area": round(n(R & ~base) / n(R), 4),
           "R_vs_exact_R": round(n(R) / n(R_exact), 3), "yellow_px": n(y), "old_visible_px": n(vis),
           "obj_seen": round(n(obj & ~new) / max(1, n(obj)), 2),
           "yellow_on_arm": round(n(y & t_arm) / n(y), 3) if y.any() else None,
           "yellow_on_obj": round(n(y & t_obj) / n(y), 3) if y.any() else None}
    return rec, {"src": src, "tgt": tgt, "exact": exact, "grey": grey, "yel": yel, "R": R | R_exact, "vis": vis}


def sheets(a):
    ids = a.ids or json.loads((E3 / "cases.json").read_text())["ids"]
    write_sheets([e3_case(i, a.seed if a.seed >= 0 else None) for i in ids], OUT, a.seed)


def write_sheets(cases, out: Path, seed):
    """cases: [audit()]. Writes sheet_<k>.png (5 scenes each) and audit.json."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    from e1_inpaint import crop_window  # noqa: PLC0415
    recs, rows = [r for r, _ in cases], []
    for rec, m in cases:
        x0, y0, x1, y1 = crop_window([m["R"]], m["R"].shape)
        h = 330
        tiles = [Image.fromarray(m[k][y0:y1, x0:x1]) for k in ("src", "exact", "grey", "yel", "tgt")]
        tiles = [t.resize((max(1, int(t.width * h / t.height)), h)) for t in tiles]
        row = Image.new("RGB", (sum(t.width for t in tiles) + 24, h + 18), "white")
        ImageDraw.Draw(row).text((3, 3), f"{rec['id']}  {rec['object']}  {rec['pose']}  repose={rec['repose']}   IoU arm "
                                 f"{rec['iou_arm']} obj {rec['iou_obj']}   source | exact map | draft grey | draft yellow"
                                 " | target", fill=(0, 0, 0))
        x = 0
        for t in tiles:
            row.paste(t, (x, 18))
            x += t.width + 6
        rows.append(row)
    for k in range(0, len(rows), 5):
        q = rows[k:k + 5]
        sh = Image.new("RGB", (max(r.width for r in q), sum(r.height for r in q)), "white")
        y = 0
        for r in q:
            sh.paste(r, (0, y))
            y += r.height
        sh.save(out / f"sheet_{k // 5 + 1}.png")
    med = lambda k, rs: round(float(np.median([r[k] for r in rs])), 3) if rs else None  # noqa: E731
    yel = [r for r in recs if r["yellow_px"]]
    summ = {"n": len(recs), "seed": seed, "rule_sha": rule_sha(), "iou_arm": med("iou_arm", recs),
            "iou_obj": med("iou_obj", recs),
            "corrected_geometry": sum(r["corrected_by"] == "geometry" for r in recs),
            "corrected_other_only": sum(r["corrected_by"] == "other" for r in recs),
            "missed_geometry_max": max(r["missed_geometry"] for r in recs),
            "correction_area_max": max(r["correction_area"] for r in recs), "R_vs_exact_R": med("R_vs_exact_R", recs),
            "yellow_nonempty": {str(v): sum(r["repose"] == v for r in yel) for v in (True, False)},
            "repose": sum(r["repose"] for r in recs), "obj_seen_min": min(r["obj_seen"] for r in recs),
            "yellow_on_arm": med("yellow_on_arm", yel), "yellow_on_obj": med("yellow_on_obj", yel)}
    (out / "audit.json").write_text(json.dumps({"summary": summ, "scenes": recs}, indent=1))
    for r in recs:
        print(r)
    print(summ)


def photos(a):
    """The rule on E1 photos: the E1y specs supply joints, grip and angle; widths and object size come from the rule."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    from e1_inpaint import crop_window, dilation_radius, layout_map, load_cases, stem  # noqa: PLC0415
    from e1y_maps import LAYERS_Y, REGIONS_Y  # noqa: PLC0415
    specs, rows = json.loads(Path("bench/e1y_specs.json").read_text()), []
    for c in load_cases():
        s = specs[c["id"]]
        if c["id"] not in a.photos:
            continue
        if len(s["arms"]) != 1 or len(s["arms"][0]["pts"]) != 3:
            raise SystemExit(f"{c['id']}: the rule draws one full arm")
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        m = {k: np.asarray(Image.open(LAYERS_Y / f"{stem(c)}_{k}.png").convert("L")) > 127 for k in ("old", "new", "obj")}
        p = s["arms"][0]["pts"]
        unit = max(math.dist(p[0], p[1]), math.dist(p[1], p[2]))          # neither segment is longer than side on
        o = s["obj"]
        spec = {"arm": {"pts": p, "hand": s["arms"][0]["hand"], "unit": unit},
                "obj": {"kind": o["kind"], "at": o["at"], "angle": o.get("angle", 0.0), "flip": o.get("flip", False)}}
        new, obj = draft(spec, src.shape[:2])
        R, _, _ = region(m["old"], new, obj, dilation_radius(src.shape[1], src.shape[0]), unit)
        grey, yel, _ = draft_maps(src, R, new, obj, m["old"], unit)
        R_y = np.asarray(Image.open(REGIONS_Y / f"{stem(c)}.png").convert("L")) > 127
        x0, y0, x1, y1 = crop_window([R | R_y], R.shape)
        h, tiles = 330, [src, layout_map(src, R_y, m), grey, yel]
        tiles = [Image.fromarray(t[y0:y1, x0:x1]) for t in tiles]
        tiles = [t.resize((max(1, int(t.width * h / t.height)), h)) for t in tiles]
        row = Image.new("RGB", (max(560, sum(t.width for t in tiles) + 18), h + 18), "white")
        ImageDraw.Draw(row).text((3, 3), f"{c['id']}   unit {unit:.0f} px   source | E1y map | draft grey | draft yellow",
                                 fill=(0, 0, 0))
        x = 0
        for t in tiles:
            row.paste(t, (x, 18))
            x += t.width + 6
        rows.append(row)
    sh = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sh.paste(r, (0, y))
        y += r.height
    sh.save(OUT / "photos.png")
    print(f"{len(rows)} photos -> {OUT / 'photos.png'}")


def self_test():
    assert rule_sha() == RULE_SHA, f"the frozen drawing rule changed: {rule_sha()} vs {RULE_SHA}"
    shape = (300, 400)
    spec = {"arm": {"pts": [[100, 100], [130, 160], [190, 150]], "hand": [210, 145], "unit": 70},
            "obj": {"kind": "bottle", "at": [208, 146], "angle": 0.0, "fore": 1.0}}
    new, obj = draft(spec, shape)
    n2, o2 = draft(spec, shape)
    assert (new == n2).all() and (obj == o2).all(), "no seed: deterministic"
    a, b = draft(spec, shape, "x"), draft(spec, shape, "x")
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and (a[0] != new).any(), "seeded, and it perturbs"
    assert (draft(spec, shape, "y")[0] != a[0]).any()
    # width follows `unit`, not the projected length: a forearm pointing at the camera keeps its thickness
    short = json.loads(json.dumps(spec))
    short["arm"]["pts"][2], short["arm"]["hand"] = [136, 160], [140, 160]
    assert draft(short, shape)[0][160 + 8, 134]
    for kind in REAL_SIZE:                               # every training object draws, up = -y, and foreshortens
        s = {"arm": spec["arm"], "obj": {"kind": kind, "at": [200, 200], "angle": 0.0}}
        o = draft(s, shape)[1]
        s["obj"]["fore"] = 0.4
        t = draft(s, shape)[1]                       # an umbrella opens instead (checked below)
        assert o.any() and (kind == "umbrella" or np.ptp(np.nonzero(t)[0]) < np.ptp(np.nonzero(o)[0])), kind
    up = draft({"arm": spec["arm"], "obj": {"kind": "umbrella", "at": [200, 250], "angle": 0.0}}, shape)[1]
    right = draft({"arm": spec["arm"], "obj": {"kind": "umbrella", "at": [200, 150], "angle": 90.0}}, shape)[1]
    assert np.nonzero(up)[0].mean() < 220 and np.nonzero(right)[1].mean() > 230
    old = np.zeros(shape, bool)
    old[200:260, 90:120] = True
    changed = np.zeros(shape, bool)
    changed[20:24, 380:384] = True
    R, base, missed = region(old, new, obj, 5, 70, changed)
    assert (R & changed).sum() == changed.sum() and not (base & changed).any() and missed.sum() == 16
    assert (region(old, new, obj, 5, 70)[0] == base).all()
    src = np.full(shape + (3,), 77, np.uint8)
    grey, yel, y = draft_maps(src, R, new, obj, old, 70)
    assert (grey[~R] == 77).all() and (yel[~y] == grey[~y]).all() and (yel[y] == MAP_YELLOW).all()
    assert not (y & (new | obj)).any() and not (y & ~R).any() and (y & old).sum() > 0.8 * old.sum()
    assert not draft_maps(src, R, new, obj, np.zeros(shape, bool), 70)[2].any()
    assert not (draft_maps(src, R, new, obj, old, 70, protected=old)[2] & old).any()
    side, below = (draft({"arm": spec["arm"], "obj": {"kind": "umbrella", "at": [200, 250], "angle": 0.0, "fore": f}},
                         shape)[1].sum() for f in (1.0, 0.5))
    assert below > side, "an umbrella seen from below shows its open canopy"
    far = {"arm": spec["arm"], "obj": {"kind": "ball", "at": [260, 145], "angle": 0.0}}
    n_, o_ = draft(far, shape)
    assert (n_ & o_).any(), "the object must touch the hand"
    hid = {"arm": {"pts": [[100, 200], [100, 130], [100, 60]], "hand": [100, 40], "unit": 70},
           "obj": {"kind": "mug", "at": [103, 48], "angle": 0.0}}
    n_, o_ = draft(hid, shape)
    assert (o_ & ~n_).sum() >= MIN_SEEN * o_.sum() and (o_ & n_).any(), "a small object stays visible and held"
    two = np.zeros(shape, bool)
    two[200:260, 90:120], two[60:64, 60:64] = True, True
    assert not draft_maps(src, np.ones(shape, bool), new, obj, two, 70)[2][50:75, 50:75].any(), "scraps are dropped"
    assert book_pose([0, -1], [1, 0]) is None and book_pose([0.3, -0.8], [0.8, 0.2]) is None, "face on: left alone"
    ang, fore, side = book_pose([0.25, -0.43], [0.35, -0.61])     # both edges point up and to the right
    assert abs(math.degrees(ang) - 30) < 2 and 0.6 < fore < 0.8 and side < 0.05, "edge-on: one thin strip along both"
    assert abs(math.degrees(book_pose([0.1, -0.2], [0.5, 0.4 - 1.4])[0])) < 40, "a long edge-on width sets the direction"
    import e1b_gen as G  # noqa: PLC0415
    assert set(REAL_SIZE) >= set(G.OBJECTS), "a training object has no real size"
    from e1y_maps import KINDS  # noqa: PLC0415
    assert set(KINDS) <= {ALIAS.get(k, k) for k in REAL_SIZE}, "a photo object has no real size"
    fingers = np.zeros(shape, bool)
    for q in range(4):
        fingers[100:140, 300 + 8 * q:304 + 8 * q] = True
    f = draft_maps(src, np.ones(shape, bool), new, obj, fingers, 70)[2]
    assert f[110:130, 300:328].all(), "gaps between fingers are closed"
    print("drafts self-test OK")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--sheets", action="store_true")
    ap.add_argument("--photos", nargs="+", help="E1 case ids: runs/e3/drafts/photos.png")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--seed", type=int, default=0, help="perturbation seed; -1 = none")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.dump:
        return dump(a)
    if a.photos:
        return photos(a)
    if a.sheets:
        return sheets(a)
    ap.print_help()


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
