"""E1y: storyboard-standard layout maps drawn from per-case construction specs (MODERN_BASE_EVAL "E1y").

Each case in bench/e1y_specs.json describes, in source-image pixels:
  old   : chains [{"pts": [[x, y], ...], "w": [w0, w1, ...]}] covering the whole arm that has to move
          (added to the user's `old` layer, never replacing it)
  arms  : the new arm(s): {"pts": [shoulder, elbow, wrist], "w": [w_shoulder, w_elbow, w_wrist],
          "hand": [x, y] (fingertip / knuckle end), "hw": hand width, "thumb": -1 | 0 | 1}
  obj   : {"kind": <name in KINDS>, "at": [x, y] (the kind's origin), "size": px per unit,
          "angle": degrees clockwise (0 = upright), "flip": bool, plus kind options}
The user's `extra` layer and the user's stick `new` / `obj` layers are kept: R_y is the dilated union of
old_y | extra | stick new | stick obj | new_y | obj_y, so the stick and the construction maps share one R.

    python bench/e1y_maps.py --build        # runs/e1/layers_y, runs/e1/regions_y(.json), previews
    python bench/e1y_maps.py --legibility   # runs/e1/e1y_legibility: 60 shuffled map crops + blank answer sheet
    python bench/e1y_maps.py --score-legibility
    python bench/e1y_maps.py --legibility --context   # re-rate kit: full scene beside each crop
    python bench/e1y_maps.py --score-legibility --context
    python bench/e1y_maps.py --self-test
    python bench/e1y_maps.py --check         # the built layers, through e1_inpaint.e1y_inputs
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SPECS = Path("bench/e1y_specs.json")
OUT = Path("runs/e1")
LAYERS_Y = OUT / "layers_y"
REGIONS_Y = OUT / "regions_y"
LEG_DIR = OUT / "e1y_legibility"
LEG_CTX_DIR = OUT / "e1y_legibility_ctx"   # re-rate: full scene (window boxed) beside each map crop
LEG_SEED = 20261217
UNIT_N = 40          # polygon resolution for ellipses


# ------------------------------------------------------------ primitives (local units) -----
def ell(cx, cy, rx, ry, a0=0.0, a1=360.0, n=UNIT_N):
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def seg(p, q, w0, w1=None):
    """Tapered quad from p (width w0) to q (width w1), plus round caps."""
    w1 = w0 if w1 is None else w1
    (x0, y0), (x1, y1) = p, q
    L = math.hypot(x1 - x0, y1 - y0) or 1e-6
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    quad = [(x0 + nx * w0 / 2, y0 + ny * w0 / 2), (x1 + nx * w1 / 2, y1 + ny * w1 / 2),
            (x1 - nx * w1 / 2, y1 - ny * w1 / 2), (x0 - nx * w0 / 2, y0 - ny * w0 / 2)]
    return [quad, ell(x0, y0, w0 / 2, w0 / 2), ell(x1, y1, w1 / 2, w1 / 2)]


def chain(pts, ws):
    out = []
    for i in range(len(pts) - 1):
        out += seg(pts[i], pts[i + 1], ws[i], ws[i + 1])
    return out


def ring(cx, cy, r_out, r_in, a0, a1, n=UNIT_N):
    """Annulus sector (for handles)."""
    a = list(np.linspace(a0, a1, n))
    outer = [(cx + r_out * math.cos(math.radians(t)), cy + r_out * math.sin(math.radians(t))) for t in a]
    inner = [(cx + r_in * math.cos(math.radians(t)), cy + r_in * math.sin(math.radians(t))) for t in a[::-1]]
    return outer + inner


def wave(x0, x1, y, amp, n=12, phase=0.0, k=1.0):
    return [(x, y + amp * math.sin(phase + k * math.pi * (x - x0) / max(1e-6, x1 - x0)))
            for x in np.linspace(x0, x1, n)]


# ------------------------------------------------------------ object kinds -----
# Local frame: origin = the kind's grip / anchor; y points DOWN (image convention); "up" is -y.
def k_umbrella(o):
    """Open umbrella, canopy above the hand. origin = grip on the handle."""
    sh = o.get("shaft", 0.95)
    top = -sh
    hw, hh = o.get("half_width", 0.62), o.get("dome", 0.36)
    ribs = 8
    xs = np.linspace(-hw, hw, ribs + 1)
    rim = top + hh * 0.55
    dome = ell(0, rim, hw, hh * 1.35, 180, 360)            # left rim -> over the top -> right rim
    scallop = []
    for i in range(ribs, 0, -1):                          # right -> left, shallow arcs curving up
        a, b = xs[i], xs[i - 1]
        for t in np.linspace(0, 1, 6)[:-1]:
            x = a + (b - a) * t
            scallop.append((x, rim - 0.06 * math.sin(math.pi * t)))
    canopy = dome + scallop
    polys = [canopy, rect(-0.018, top - hh * 0.7, 0.018, 0.08)]          # shaft through to the handle
    polys += [ell(0, top - hh * 0.85, 0.03, 0.06)]                        # ferrule
    polys += seg((0, 0.08), (0, 0.14), 0.05) + [ring(0.07, 0.14, 0.095, 0.045, 0, 180)]   # J handle
    return polys


def k_flag(o):
    """Flag on a pole; origin = grip on the pole; cloth flies to +x (flip for -x)."""
    top, bot = -o.get("above", 1.0), o.get("below", 0.3)
    cw, ch = o.get("cloth_w", 0.75), o.get("cloth_h", 0.5)
    amp = o.get("amp", 0.05)
    pole = [rect(-0.02, top, 0.02, bot), ell(0, top - 0.03, 0.04, 0.04)]
    upper = wave(0, cw, top + 0.02, amp, phase=0.0, k=1.6)
    lower = wave(0, cw, top + ch, amp, phase=0.4, k=1.6)
    cloth = upper + [(cw + 0.02, (upper[-1][1] + lower[-1][1]) / 2)] + lower[::-1]
    return pole + [cloth]


def k_mug(o):
    """Mug, origin = body centre; handle on +x."""
    w, h = o.get("w", 0.36), o.get("h", 0.46)
    body = [(-w, -h), (w, -h), (w * 0.94, h), (-w * 0.94, h)]
    return [body, ell(0, h, w * 0.94, 0.05), ring(w * 0.98, 0.0, 0.26, 0.15, -80, 80)]


def k_teacup(o):
    """Teacup on a saucer; origin = cup centre."""
    return [[(-0.42, -0.3), (0.42, -0.3), (0.28, 0.25), (-0.28, 0.25)], ell(0, 0.25, 0.28, 0.06),
            ring(0.4, -0.05, 0.19, 0.1, -90, 90), ell(0, 0.33, 0.62, 0.09)]


def k_wineglass(o):
    """Wine glass; origin = middle of the stem (where it is held)."""
    bowl = [(-0.3, -1.05), (0.3, -1.05)] + ell(0, -0.72, 0.3, 0.33, 0, 180)
    return [bowl, rect(-0.03, -0.42, 0.03, 0.32), ell(0, 0.33, 0.24, 0.05)]


def k_guitar(o):
    """Acoustic guitar; origin = body centre (between bouts); neck towards -y before rotation."""
    lower, upper = ell(0, 0.33, 0.4, 0.38), ell(0, -0.17, 0.31, 0.3)
    waist = [(-0.3, -0.1), (0.3, -0.1), (0.36, 0.25), (-0.36, 0.25)]
    neck = rect(-0.055, -1.25, 0.055, -0.35)
    head = [(-0.075, -1.25), (0.075, -1.25), (0.065, -1.47), (-0.065, -1.47)]
    return [lower, upper, waist, neck, head]


def k_ball(o):
    return [ell(0, 0, 0.5, 0.5)]


def k_amfootball(o):
    """American football (prolate, pointed ends), long axis along x."""
    top = [(x, -0.3 * (1 - (x / 0.5) ** 2) ** 0.8) for x in np.linspace(-0.5, 0.5, 30)]
    bot = [(x, -y) for x, y in top[::-1]]
    return [top + bot]


def k_helmet(o):
    """Football helmet seen from the side, facing +x; origin = centre of the shell. The face mask is drawn
    as separate bars so its gaps show: the bars are what make the silhouette read as a football helmet."""
    shell = ell(0, 0, 0.52, 0.47)
    jaw = [(-0.05, 0.25), (0.4, 0.18), (0.4, 0.42), (0.02, 0.5)]
    polys = [shell, jaw]
    for y in (0.02, 0.22, 0.42):
        polys += seg((0.38, y), (0.72, y + 0.04), 0.07)
    polys += seg((0.72, 0.04), (0.74, 0.48), 0.07)
    return polys


def k_trophy(o):
    """Cup trophy; origin = middle of the bowl."""
    bowl = [(-0.4, -0.45), (0.4, -0.45)] + ell(0, -0.1, 0.4, 0.45, 0, 180)
    handles = [ring(-0.4, -0.15, 0.22, 0.12, 90, 270), ring(0.4, -0.15, 0.22, 0.12, -90, 90)]
    stem = rect(-0.06, 0.3, 0.06, 0.55)
    base = [(-0.18, 0.55), (0.18, 0.55), (0.3, 0.8), (-0.3, 0.8)]
    return [bowl] + handles + [stem, base, rect(-0.35, 0.8, 0.35, 0.9)]


def k_scroll(o):
    """Rolled diploma; long axis along x; origin = centre."""
    L, t = o.get("len", 1.0), o.get("thick", 0.16)
    return [rect(-L / 2, -t / 2, L / 2, t / 2), ell(-L / 2, 0, t * 0.3, t / 2), ell(L / 2, 0, t * 0.3, t / 2),
            rect(-0.05, -t * 0.62, 0.05, t * 0.62)]


def k_balloon(o):
    """Balloon on a string; origin = where the hand holds the string."""
    sl = o.get("string", 1.2)
    cy = -sl - 0.5
    body = ell(0, cy, 0.4, 0.5)
    knot = [(-0.05, cy + 0.53), (0.05, cy + 0.53), (0, cy + 0.46)]
    pts = [(0.06 * math.sin(3 * math.pi * t), cy + 0.53 + t * (0 - cy - 0.53)) for t in np.linspace(0, 1, 9)]
    string = chain(pts, [o.get("string_w", 0.022)] * len(pts))
    return [body, knot] + string


def k_bouquet(o):
    """Bouquet: a fan of distinct flower heads over a paper cone; origin = grip on the wrapped stems."""
    polys = [[(-0.1, 0.1), (0.1, 0.1), (0.38, -0.5), (-0.38, -0.5)], rect(-0.07, 0.1, 0.07, 0.42)]
    polys.append(ell(0, -0.6, 0.36, 0.18))
    for a in np.linspace(200, 340, 6):                    # outer ring: bumps make the outline read as flowers
        polys.append(ell(0.42 * math.cos(math.radians(a)), -0.55 + 0.42 * math.sin(math.radians(a)), 0.13, 0.13, n=16))
    for a in (235, 270, 305):
        polys.append(ell(0.22 * math.cos(math.radians(a)), -0.55 + 0.22 * math.sin(math.radians(a)), 0.13, 0.13, n=16))
    return polys


def k_mic(o):
    """Handheld microphone; origin = grip; head towards -y."""
    return [[(-0.045, 0.42), (0.045, 0.42), (0.075, -0.32), (-0.075, -0.32)], rect(-0.09, -0.4, 0.09, -0.3),
            ell(0, -0.52, 0.15, 0.16)]


def k_candle(o):
    """Lit candle; origin = grip around the candle's lower part."""
    h = o.get("h", 1.0)
    flame = [(0, -h - 0.36)] + ell(0, -h - 0.12, 0.07, 0.1, -20, 200)
    return [rect(-0.1, -h, 0.1, 0.25), ell(0, -h, 0.1, 0.03), rect(-0.01, -h - 0.06, 0.01, -h), flame]


def k_bottle(o):
    """Bottle; origin = middle of the body (the grip); neck towards -y."""
    return [rect(-0.17, -0.42, 0.17, 0.5), [(-0.17, -0.42), (0.17, -0.42), (0.065, -0.62), (-0.065, -0.62)],
            rect(-0.065, -0.95, 0.065, -0.6)]


def k_lantern(o):
    """Hand lantern; origin = top of the carrying ring (the grip)."""
    return [ring(0, 0.12, 0.12, 0.07, 180, 360), rect(-0.02, 0.1, 0.02, 0.2),
            [(-0.12, 0.2), (0.12, 0.2), (0.26, 0.34), (-0.26, 0.34)],
            rect(-0.22, 0.34, 0.22, 0.84), rect(-0.27, 0.84, 0.27, 0.92), rect(-0.2, 0.92, 0.2, 0.98)]


def k_book(o):
    """Closed book facing the viewer with its spine edge on -x; origin = centre."""
    w, h, t = o.get("w", 0.72), o.get("h", 1.0), o.get("t", 0.12)
    cover = rect(-w / 2, -h / 2, w / 2, h / 2)
    edge = [(w / 2, -h / 2), (w / 2 + t, -h / 2 + t * 0.6), (w / 2 + t, h / 2 + t * 0.6), (w / 2, h / 2)]
    bottom = [(-w / 2, h / 2), (w / 2, h / 2), (w / 2 + t, h / 2 + t * 0.6), (-w / 2 + t, h / 2 + t * 0.6)]
    return [cover, edge, bottom]


def k_camera(o):
    """Compact camera, three-quarter view: body with the lens barrel sticking out towards +x."""
    body = rect(-0.5, -0.3, 0.42, 0.3)
    return [body, ell(-0.5, 0, 0.05, 0.3), ell(0.42, 0, 0.05, 0.3), rect(-0.35, -0.42, -0.05, -0.3),
            rect(0.36, -0.2, 0.7, 0.2), ell(0.7, 0, 0.06, 0.2)]


def k_camera_front(o):
    """Camera seen from the front (pictogram shape): wide body, viewfinder hump, shutter button."""
    return [rect(-0.5, -0.3, 0.5, 0.32), ell(-0.5, 0.01, 0.05, 0.31), ell(0.5, 0.01, 0.05, 0.31),
            [(-0.18, -0.3), (0.18, -0.3), (0.12, -0.48), (-0.12, -0.48)], rect(0.26, -0.4, 0.4, -0.3)]


def k_icecream(o):
    """Ice cream cone; origin = grip on the cone."""
    cone = [(-0.22, -0.45), (0.22, -0.45), (0, 0.55)]
    scoop = ell(0, -0.64, 0.34, 0.27)
    drips = [ell(x, -0.44, 0.07, 0.07, n=12) for x in (-0.24, -0.08, 0.08, 0.24)]
    return [cone, scoop] + drips


def k_branch(o):
    """Cherry blossom branch; origin = grip near the cut end; tip towards -y."""
    rng = random.Random(o.get("seed", 5))
    main = [(0, 0.25), (0.03, -0.2), (0.1, -0.6), (0.12, -1.0), (0.2, -1.3)]
    polys = chain(main, [0.05, 0.045, 0.035, 0.025, 0.015])
    twigs = [((0.05, -0.45), (-0.25, -0.75)), ((0.11, -0.8), (0.4, -1.0)), ((0.12, -1.05), (-0.12, -1.35))]
    for p, q in twigs:
        polys += seg(p, q, 0.025, 0.012)
    for p in [q for _, q in twigs] + [main[-1], main[-2], (0.07, -0.42), (-0.1, -0.6), (0.25, -0.9)]:
        for _ in range(4):
            polys.append(ell(p[0] + rng.uniform(-0.08, 0.08), p[1] + rng.uniform(-0.08, 0.08), 0.055, 0.055, n=12))
    return polys


def k_basket(o):
    """Fruit basket with a handle arch; origin = middle of the basket's rim."""
    bowl = [(-0.55, 0.0), (0.55, 0.0), (0.42, 0.42), (-0.42, 0.42)]
    fruit = [ell(x, -0.06, 0.15, 0.13, n=16) for x in (-0.36, -0.12, 0.12, 0.36)] + [ell(0, -0.18, 0.15, 0.13, n=16)]
    handle = ring(0, 0.0, 0.52, 0.45, 180, 360)
    return [bowl, ell(0, 0.42, 0.42, 0.05)] + fruit + [handle]


KINDS = {"umbrella": k_umbrella, "flag": k_flag, "mug": k_mug, "teacup": k_teacup, "wineglass": k_wineglass,
         "guitar": k_guitar, "ball": k_ball, "amfootball": k_amfootball, "helmet": k_helmet, "trophy": k_trophy,
         "scroll": k_scroll, "balloon": k_balloon, "bouquet": k_bouquet, "mic": k_mic, "candle": k_candle,
         "bottle": k_bottle,
         "lantern": k_lantern, "book": k_book, "camera": k_camera, "camera_front": k_camera_front, "icecream": k_icecream, "branch": k_branch,
         "basket": k_basket}


def place(polys, at, size, angle=0.0, flip=False, sx=1.0):
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    out = []
    for poly in polys:
        q = []
        for x, y in poly:
            x = (-x if flip else x) * sx
            q.append((at[0] + size * (x * ca - y * sa), at[1] + size * (x * sa + y * ca)))
        out.append(q)
    return out


def raster(polys, shape) -> np.ndarray:
    from PIL import Image, ImageDraw  # noqa: PLC0415
    H, W = shape
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        if len(p) >= 3:
            d.polygon([(float(x), float(y)) for x, y in p], fill=255)
    return np.asarray(im) > 0


# ------------------------------------------------------------ arms -----
def arm_polys(a):
    pts, ws = a["pts"], a["w"]
    polys = chain(pts, ws)
    if "hand" in a:
        wx, wy = pts[-1]
        hx, hy = a["hand"]
        hw = a.get("hw", ws[-1] * 1.3)
        polys += seg((wx, wy), (hx, hy), ws[-1] * 1.05, hw)          # palm + fingers as a mitten
        polys.append(ell(hx, hy, hw / 2, hw / 2))
        th = a.get("thumb", 0)
        if th:
            L = math.hypot(hx - wx, hy - wy) or 1.0
            ux, uy = (hx - wx) / L, (hy - wy) / L
            nx, ny = -uy * th, ux * th
            base = (wx + ux * L * 0.35 + nx * hw * 0.35, wy + uy * L * 0.35 + ny * hw * 0.35)
            tip = (base[0] + ux * L * 0.45 + nx * hw * 0.45, base[1] + uy * L * 0.45 + ny * hw * 0.45)
            polys += seg(base, tip, hw * 0.38, hw * 0.3)
    return polys


def construction(spec, shape):
    """(old_y, new_y, obj_y) bool masks from one case spec."""
    old = np.zeros(shape, bool)
    for ch in spec.get("old", []):
        old |= raster(chain(ch["pts"], ch["w"]), shape)
    new = np.zeros(shape, bool)
    for a in spec.get("arms", []):
        new |= raster(arm_polys(a), shape)
    o = spec["obj"]
    polys = place(KINDS[o["kind"]](o), o["at"], o["size"], o.get("angle", 0.0), o.get("flip", False),
                  o.get("sx", 1.0))
    obj = raster(polys, shape)
    for extra in o.get("parts", []):            # optional extra kinds composed into one object
        obj |= raster(place(KINDS[extra["kind"]](extra), extra["at"], extra["size"], extra.get("angle", 0.0),
                            extra.get("flip", False), extra.get("sx", 1.0)), shape)
    return old, new, obj


# ------------------------------------------------------------ build -----
def build(args=None, only=None):
    from PIL import Image  # noqa: PLC0415
    from e1_inpaint import (MAP_ARM, MAP_GREY, MAP_OBJ, crop_window, disk_dilate, dilation_radius, layout_map,  # noqa: F401, PLC0415
                            load_cases, load_inputs, stem)
    specs = json.loads(SPECS.read_text())
    LAYERS_Y.mkdir(parents=True, exist_ok=True)
    REGIONS_Y.mkdir(parents=True, exist_ok=True)
    (OUT / "e1y_previews").mkdir(parents=True, exist_ok=True)
    table = json.loads((OUT / "regions_y.json").read_text()) if (OUT / "regions_y.json").exists() else {}
    missing = []
    for c in load_cases():
        if only and str(c["n"]) not in only:
            continue
        if c["id"] not in specs:
            missing.append(c["id"])
            continue
        src, L, _, _ = load_inputs(c)
        H, W = src.shape[:2]
        z = np.zeros((H, W), bool)
        old_y, new_y, obj_y = construction(specs[c["id"]], (H, W))
        old_y |= L.get("old", z)
        d = dilation_radius(W, H)
        R = disk_dilate(old_y | L.get("extra", z) | L.get("new", z) | L.get("obj", z) | new_y | obj_y, d)
        win = crop_window([R], (H, W))
        for name, m in (("old", old_y), ("new", new_y), ("obj", obj_y)):
            Image.fromarray(m.astype(np.uint8) * 255).save(LAYERS_Y / f"{stem(c)}_{name}.png")
        Image.fromarray(R.astype(np.uint8) * 255).save(REGIONS_Y / f"{stem(c)}.png")
        table[c["id"]] = {"window": list(win), "d": d, "area_frac": float(R.mean())}
        stick = layout_map(src, R, {"obj": L.get("obj", z), "new": L.get("new", z)})
        cons = layout_map(src, R, {"obj": obj_y, "new": new_y})
        x0, y0, x1, y1 = win
        tiles = [src[y0:y1, x0:x1], stick[y0:y1, x0:x1], cons[y0:y1, x0:x1]]
        th = 420
        tw = int(th * (x1 - x0) / max(1, y1 - y0))
        sheet = Image.new("RGB", (tw * 3 + 20, th), "white")
        for i, t in enumerate(tiles):
            sheet.paste(Image.fromarray(t).resize((tw, th)), (i * (tw + 10), 0))
        sheet.save(OUT / "e1y_previews" / f"{stem(c)}.png")
        print(f"  {stem(c)}: R {R.mean():.3f} window {win}")
    (OUT / "regions_y.json").write_text(json.dumps(table, indent=1))
    if missing:
        print("no spec yet:", missing)


def construction_layers(c):
    """{'obj', 'new'} bool masks from runs/e1/layers_y (for the e1y_constr generation arm)."""
    from PIL import Image  # noqa: PLC0415
    from e1_inpaint import stem  # noqa: PLC0415
    return {k: np.asarray(Image.open(LAYERS_Y / f"{stem(c)}_{k}.png")) >= 128 for k in ("obj", "new")}


def region_y(c):
    from PIL import Image  # noqa: PLC0415
    from e1_inpaint import stem  # noqa: PLC0415
    return np.asarray(Image.open(REGIONS_Y / f"{stem(c)}.png")) >= 128


# ------------------------------------------------------------ legibility gate -----
def legibility(args=None):
    """60 map crops (30 stick + 30 construction), shuffled, numbered; blank answers.json for the rater.

    With --context: each panel is [unedited full scene, window boxed in yellow | map crop], same order."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    ctx = bool(getattr(args, "context", False))
    LEG_DIR = LEG_CTX_DIR if ctx else globals()["LEG_DIR"]
    from e1_inpaint import layout_map, load_cases, load_inputs  # noqa: PLC0415
    regions = json.loads((OUT / "regions_y.json").read_text())
    if (LEG_DIR / "answers.json").exists():
        raise SystemExit(f"{LEG_DIR}/answers.json exists; not overwriting a rating")
    LEG_DIR.mkdir(parents=True, exist_ok=True)
    items = [(c, kind) for c in load_cases() for kind in ("stick", "constr")]
    random.Random(LEG_SEED).shuffle(items)
    answers, key = [], []
    for n, (c, kind) in enumerate(items):
        src, L, _, _ = load_inputs(c)
        z = np.zeros(src.shape[:2], bool)
        R = region_y(c)
        lay = {"obj": L.get("obj", z), "new": L.get("new", z)} if kind == "stick" else construction_layers(c)
        m = layout_map(src, R, lay)
        x0, y0, x1, y1 = regions[c["id"]]["window"]
        mid = f"map_{n:02d}"
        im = Image.fromarray(m[y0:y1, x0:x1])
        k = 640 / max(im.size)                       # same viewing size for every map (small crops upscaled)
        im = im.resize((round(im.size[0] * k), round(im.size[1] * k)), Image.NEAREST if k > 1 else Image.LANCZOS)
        if ctx:
            sc = Image.fromarray(src)
            ImageDraw.Draw(sc).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 230, 0),
                                         width=max(3, round(max(sc.size) / 250)))
            ks = 640 / max(sc.size)
            sc = sc.resize((round(sc.size[0] * ks), round(sc.size[1] * ks)), Image.LANCZOS)
            panel = Image.new("RGB", (sc.size[0] + 20 + im.size[0], max(sc.size[1], im.size[1])), "white")
            panel.paste(sc, (0, 0))
            panel.paste(im, (sc.size[0] + 20, 0))
            im = panel
        im.save(LEG_DIR / f"{mid}.png")
        answers.append({"map": mid, "who": "", "hand": "", "object": ""})
        key.append({"map": mid, "id": c["id"], "kind": kind, "instruction": c["instruction"]})
    (LEG_DIR / "answers.json").write_text(json.dumps(answers, indent=1))
    (LEG_DIR / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} maps -> {LEG_DIR}; fill answers.json (who / which hand / what object), "
          f"do not open key.json")


def score_legibility(args=None):
    """After Claude has marked each answer `ok` true/false against the key (answers + key side by side)."""
    d = LEG_CTX_DIR if getattr(args, "context", False) else LEG_DIR
    marks = json.loads((d / "marks.json").read_text())
    key = {k["map"]: k for k in json.loads((d / "key.json").read_text())}
    tot = {"stick": 0, "constr": 0}
    for m in marks:
        if m["ok"]:
            tot[key[m["map"]]["kind"]] += 1
    s, y = tot["stick"], tot["constr"]
    print(f"legible: construction {y}/30, stick {s}/30")
    ok = y >= 24 and y - s >= 6
    print("gate:", "PASS -> generate Cs and Cy" if ok else
          "FAIL -> redraw the failing construction maps once, re-rate those; if it still fails, E1y stops")


# ------------------------------------------------------------ self-test -----
def self_test():
    shape = (200, 300)
    for name, fn in KINDS.items():
        m = raster(place(fn({}), (150, 120), 60), shape)
        assert m.any(), name
    a = {"pts": [[50, 50], [80, 100], [120, 120]], "w": [24, 18, 14], "hand": [140, 118], "hw": 18, "thumb": 1}
    m = raster(arm_polys(a), shape)
    assert m[100, 80] and m[118, 138] and not m[10, 10]
    # widths taper: the shoulder end is wider than the wrist end
    spec = {"old": [{"pts": [[60, 60], [60, 150]], "w": [20, 20]}], "arms": [a],
            "obj": {"kind": "mug", "at": [160, 120], "size": 40}}
    old, new, obj = construction(spec, shape)
    assert old[100, 60] and new.any() and obj[120, 160]
    from e1_inpaint import MAP_ARM, MAP_GREY, MAP_OBJ, layout_map  # noqa: PLC0415
    R = old | new | obj
    src = np.full(shape + (3,), 77, np.uint8)
    mp = layout_map(src, R, {"obj": obj, "new": new})
    cols = {tuple(v) for v in mp[R].reshape(-1, 3)}
    assert cols <= {MAP_GREY, MAP_OBJ, MAP_ARM}, cols
    assert (mp[~R] == 77).all()
    print("e1y_maps self-test OK")


def check_built():
    """CPU check on the built layers, through the generator's own input path (e1_inpaint.e1y_inputs):
    Cs and Cy share R_y and the window; every shape lies inside R_y; the map palette is exact; the maps differ
    only inside R_y; an inpaint result pasted back changes nothing outside R_y."""
    from PIL import Image  # noqa: PLC0415
    from e1_inpaint import MAP_ARM, MAP_GREY, MAP_OBJ, composite_exact, e1y_inputs, layout_map, load_cases  # noqa: PLC0415
    rng = np.random.default_rng(0)
    n = 0
    for c in load_cases():
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        Rs, ws, ls = e1y_inputs(c, "e1y_stick", src)
        Ry, wy, ly = e1y_inputs(c, "e1y_constr", src)
        assert (Rs == Ry).all() and ws == wy, c["id"]
        for k in ("obj", "new"):
            assert not (ly[k] & ~Ry).any(), (c["id"], k, "construction shape outside R_y")
            assert ly[k].any(), (c["id"], k, "empty construction layer")
        ms, my = layout_map(src, Ry, ls), layout_map(src, Ry, ly)
        for m in (ms, my):
            cols = {tuple(v) for v in m[Ry].reshape(-1, 3)}
            assert cols <= {MAP_GREY, MAP_OBJ, MAP_ARM}, (c["id"], cols)
        assert (ms[~Ry] == src[~Ry]).all() and (my[~Ry] == src[~Ry]).all()
        gen = rng.integers(0, 256, src.shape, dtype=np.uint8)
        out = composite_exact(src, gen, Ry)
        assert (out[~Ry] == src[~Ry]).all()
        n += 1
    print(f"e1y built-layer check OK on {n} cases")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("build", "legibility", "score-legibility", "self-test", "check", "context"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.check:
        check_built()
    elif a.build:
        build(a, a.only)
    elif a.legibility:
        legibility(a)
    elif a.score_legibility:
        score_legibility(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
