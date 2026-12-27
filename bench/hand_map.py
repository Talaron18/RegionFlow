"""Maps with a posed 3D hand (MODERN_BASE_EVAL "3D hand maps"). CPU only, numpy; no model, no licensed hand asset.

The hand is a jointed skeleton of tapered capsules at adult size (palm, four fingers with three segments, thumb with three). It sits
at the draft's wrist, on the measured side of the body. The object keeps its draft shape and size, gets a thickness, and is moved to
the hand. The fingers close until they touch it, a depth buffer decides what is seen, and the result is painted in the two colours
the LoRA knows: blue for arm and hand, red for the object.

    python bench/hand_map.py --self-test
    python bench/hand_map.py --sheet            # runs/hand_map/: review sheet, maps, facts.json
Axes: x right, y UP, z towards the viewer, metres; origin = wrist. Hand frame: f along the fingers, r towards the thumb side,
n out of the palm. Right hand r = f x n, left hand r = n x f."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafts as D  # noqa: E402
import e1_inpaint as E  # noqa: E402
import e1y_maps as Y  # noqa: E402
import fresh_drafts as F  # noqa: E402
import pose_rule as P  # noqa: E402
import pose_test as T  # noqa: E402

OUT = Path("runs/hand_map")
FINGERS = {  # knuckle (f, r) and the three segment lengths, metres; first radius, last radius
    "index": ((0.092, 0.028), (0.045, 0.026, 0.020), (0.0098, 0.0075)), "middle": ((0.095, 0.008), (0.050, 0.030, 0.021), (0.0100, 0.0077)),
    "ring": ((0.089, -0.012), (0.046, 0.028, 0.021), (0.0095, 0.0072)), "pinky": ((0.080, -0.030), (0.036, 0.021, 0.019), (0.0085, 0.0064))}
SPREAD = {"index": 5.0, "middle": 0.0, "ring": -5.0, "pinky": -11.0}      # degrees towards the thumb side, open hand
THUMB_AT, THUMB_LEN, THUMB_R = (0.026, 0.028, 0.008), (0.045, 0.034, 0.028), (0.0125, 0.0088)
TIP, SEAT = 35, 0.066                                                       # hand tipped back, degrees; the edge this far along the hand
STEM_DEPTH, STEM_Y = 50, 0.475                                               # degrees towards the viewer; middle of the stem, trophy units below its centre
WRAP_DEPTH, WRAP_AT = 62, 0.102                                             # degrees towards the viewer; place along the hand, metres
FLEX_MAX = (85, 95, 60)
ROLL_MAX = {"supination": 90, "pronation": 80}                              # forearm alone; a hanging straight arm adds the shoulder
HANG_EXTRA, BEND_MAX, PEN_TOL = 60, 45, 0.004
SKIN = 0.004                                                                # the palm may give way this much
LOW = 0.572                                                                 # the drawn book reaches this far below its centre (its edge is drawn)
FOREARM = 0.90                                                              # forearm / upper arm of an adult
PARTS = ("arm", "palm", *FINGERS, "thumb", "object")
# thumb segment directions in the hand frame (f, r, n): open, closed
THUMB = {"slab": (((.42, .38, .82), (.80, .10, .60), (.93, -.10, .25)), ((.48, .30, .80), (.90, -.10, .15), (.95, -.20, -.10))),
         "hook": (((.75, .62, -.05), (.97, .10, -.15), (.97, -.05, -.10)), ((.75, .62, .05), (.97, .10, .05), (.97, -.05, .10))),
         "wrap": (((.45, .80, .40), (.30, .60, .74), (.15, .35, .92)), ((.50, .62, .60), (.30, .20, .93), (.20, -.05, .98))),
         "under": (((.35, .88, .32), (.25, .62, .74), (.22, .35, .91)), ((.42, .74, .52), (.30, .20, .93), (.25, -.05, .97))),
         "ball": (((.45, .85, .28), (.40, .75, .53), (.30, .55, .78)), ((.45, .75, .48), (.40, .45, .80), (.25, .05, .97))),
         "bar": (((.55, .50, .67), (.70, .20, .68), (.60, -.10, .79)), ((.50, .42, .76), (.70, .05, .71), (.68, -.25, .69)))}


def unit(v):
    return np.asarray(v, float) / max(1e-9, np.linalg.norm(v))


def rot(v, axis, deg):
    a, k = math.radians(deg), unit(axis)
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * (k @ v) * (1 - math.cos(a))


def frame(f, n, side):
    """(f, r, n) orthonormal, for the right or the left hand."""
    f = unit(f)
    n = unit(np.asarray(n, float) - f * (np.asarray(n, float) @ f))
    return f, (np.cross(f, n) if side == "r" else np.cross(n, f)), n


def skeleton(fr, flex, thumb):
    """{part: [(p, q, rp, rq)]}. flex: {finger: three angles in degrees}; thumb: three unit directions in the hand frame."""
    M = np.array(fr).T
    w = lambda a, b, c: M @ np.array([a, b, c], float)  # noqa: E731
    out = {"palm": [(w(0.004, k[1] * 0.45, 0), w(*k, 0), 0.0135, 0.0115) for k, _, _ in FINGERS.values()]}
    out["palm"] += [(w(0.012, 0.016, 0.004), w(0.052, 0.034, 0.009), 0.0135, 0.0120), (w(0.030, 0.026, 0.004), w(0.088, 0.026, 0.0), 0.011, 0.010),
                    (w(0.012, -0.014, 0.004), w(0.060, -0.028, 0.004), 0.014, 0.012)]
    for name, (k, L, (r0, r1)) in FINGERS.items():
        p, ang, seg = w(*k, 0), 0.0, []
        close = min(1.0, flex[name][0] / 60)                               # spread fingers come together as they bend
        d0 = rot(fr[0], np.cross(fr[0], fr[1]), flex[name][3] if len(flex[name]) > 3 else SPREAD[name] * (1 - close))
        side = np.cross(d0, fr[2])
        for j in range(3):
            ang += flex[name][j]
            q = p + L[j] * rot(d0, side, ang)
            seg.append((p, q, r0 + (r1 - r0) * j / 3, r0 + (r1 - r0) * (j + 1) / 3))
            p = q
        out[name] = seg
    p, seg = w(*THUMB_AT), []
    for j in range(3):
        q = p + THUMB_LEN[j] * (M @ unit(thumb[j]))
        seg.append((p, q, THUMB_R[0] + (THUMB_R[1] - THUMB_R[0]) * j / 3, THUMB_R[0] + (THUMB_R[1] - THUMB_R[0]) * (j + 1) / 3))
        p = q
    out["thumb"] = seg
    return out


class Object3D:
    """The draft silhouette with a thickness: a slab for the book, rounded parts for the rest. Symmetric about its own middle depth."""

    def __init__(self, kind, at, angle, flip, px, wrist, shape, z):
        from scipy import ndimage  # noqa: PLC0415
        self.px, self.wrist, self.z, self.shape = px, wrist, z, shape
        size = D.REAL_SIZE[kind][0]
        polys = Y.place(Y.KINDS[D.ALIAS.get(kind, kind)](D.REAL_SIZE[kind][1]), at, size * px, angle, flip)
        self.mask, self.half = Y.raster(polys, shape), np.zeros(shape)
        if kind == "book":
            self.half[self.mask] = 0.06 * size
            self.edge = ndimage.distance_transform_edt(np.pad(self.mask, 1))[1:-1, 1:-1] / px
            return
        for q in polys:
            m = Y.raster([q], shape)
            if m.any():
                d = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] / px
                self.half = np.maximum(self.half, np.where(m, np.sqrt(np.maximum(0, d * (2 * d.max() - d))), 0))
        self.edge = ndimage.distance_transform_edt(np.pad(self.mask, 1))[1:-1, 1:-1] / px

    def depth(self, p, r):
        """How deep (m) the ball (p, r) is inside, tested on 27 points of the ball; 0 when it only touches."""
        g = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], float)
        g /= np.maximum(1, np.linalg.norm(g, axis=1))[:, None]
        q = p + g * r
        x, y = np.rint(self.wrist[0] + q[:, 0] * self.px).astype(int), np.rint(self.wrist[1] - q[:, 1] * self.px).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < self.shape[1]) & (y < self.shape[0])
        h, e = np.zeros(len(q)), np.zeros(len(q))
        h[ok], e[ok] = self.half[y[ok], x[ok]], self.edge[y[ok], x[ok]]
        return float(np.minimum(np.maximum(0, h - np.abs(q[:, 2] - self.z)), e).max())     # the shorter way out


def balls(seg, step=0.5):
    p, q, a, b = seg
    n = max(2, int(np.linalg.norm(q - p) / (min(a, b) * step)) + 1)
    return [(p + (q - p) * t, a + (b - a) * t) for t in np.linspace(0, 1, n)]


def deepest(segs, obj):
    return max(obj.depth(p, r) for s in segs for p, r in balls(s, 1.0))


def close_hand(fr, obj, grip, start, limit, tol=PEN_TOL, back_thumb=False, open_first=False):
    """Bend every finger joint by joint, and the thumb from open to closed, until it touches the object."""
    flex = {k: list(start[k] if isinstance(start, dict) else start) for k in FINGERS}
    th = [np.array(q, float) for q in THUMB[grip]]
    mix = lambda t: [unit(th[0][j] * (1 - t) + th[1][j] * t) for j in range(3)]  # noqa: E731
    touch = {}
    for name in FINGERS:
        ok = lambda fx, name=name: deepest(skeleton(fr, {**flex, name: fx}, mix(0))[name], obj) <= tol  # noqa: E731
        while open_first and max(flex[name]) > 0 and not ok(flex[name]):     # a finger that starts inside opens first
            flex[name] = [max(0, q - 5) for q in flex[name]]
        for _ in range(40):
            moved = False
            for j in (0, 1, 2):
                fx = list(flex[name])
                fx[j] = min((limit[name] if isinstance(limit, dict) else limit)[j], fx[j] + 5)
                if fx[j] > flex[name][j] and ok(fx):
                    flex[name], moved = fx, True
                elif fx[j] > flex[name][j]:
                    touch[name] = True
            if not moved:
                break
    # the thumb: between open and closed, lifted towards the viewer as far as needed, never through the object, its tip as near as possible
    way = -1.0 if back_thumb else 1.0
    lift, best = way * np.array([fr[k][2] for k in range(3)]), None
    for t in np.linspace(0, 1, 9):
        for up in np.linspace(0, 1.6, 9):
            for back in (0.0, 0.5, 1.0, 1.5, 2.0):
                q = [unit(v + lift * k) for v, k in zip(mix(t), (up, up * (1 - 0.5 * back), -back * 0.8))]
                seg = skeleton(fr, flex, q)["thumb"]
                deep = deepest(seg, obj)
                tip = seg[2][1]
                gap = next((g for g in np.arange(0, 0.05, 0.002) if obj.depth(tip - np.array([0, 0, way * g]), THUMB_R[1]) > 0), 0.06)
                cost = 100 * max(0, deep - PEN_TOL) + gap + 0.004 * up + 0.003 * back
                if best is None or cost < best[0]:
                    best = (cost, q, gap)
    touch = {k: max(obj.depth(p, r + 0.004) for sg in skeleton(fr, flex, best[1])[k] for p, r in balls(sg, 1.0)) > 0 for k in FINGERS}
    touch["thumb"] = bool(best[2] <= 0.006) or max(obj.depth(p, r + 0.004) for sg in skeleton(fr, flex, best[1])["thumb"][1:] for p, r in balls(sg, 1.0)) > 0
    return flex, best[1], touch


def render(parts, obj, px, wrist, shape):
    """(label image, depth, normal shade): nearest surface per pixel; label = index in PARTS + 1, 0 = nothing."""
    lab, dep, shade = np.zeros(shape, int), np.full(shape, -np.inf), np.zeros(shape)
    for name, segs in parts.items():
        for s in segs:
            for p, r in balls(s, 0.2):
                cx, cy, rp = wrist[0] + p[0] * px, wrist[1] - p[1] * px, r * px
                x0, x1, y0, y1 = max(0, int(cx - rp)), min(shape[1], int(cx + rp) + 2), max(0, int(cy - rp)), min(shape[0], int(cy + rp) + 2)
                if x0 >= x1 or y0 >= y1:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                k = 1 - ((xx - cx) ** 2 + (yy - cy) ** 2) / rp ** 2
                z = np.where(k >= 0, p[2] + r * np.sqrt(np.maximum(0, k)), -np.inf)
                w = z > dep[y0:y1, x0:x1]
                dep[y0:y1, x0:x1][w], lab[y0:y1, x0:x1][w], shade[y0:y1, x0:x1][w] = z[w], PARTS.index(name) + 1, np.sqrt(np.maximum(0, k))[w]
    z = np.where(obj.mask, obj.z + obj.half, -np.inf)
    w = z > dep
    dep[w], lab[w], shade[w] = z[w], PARTS.index("object") + 1, 0.55 + 0.45 * (obj.half / obj.half.max())[w]
    return lab, dep, shade


def arm_axes(spec, deep=False):
    S, E_, W = (np.array(p, float) for p in spec["arm"]["pts"])
    f0 = unit([W[0] - E_[0], E_[1] - W[1], 0])
    if deep:
        seen = min(1.0, np.linalg.norm(W - E_) / (FOREARM * spec["arm"]["unit"]))
        f0 = f0 * seen + np.array([0, 0, math.sqrt(1 - seen ** 2)])
    up = np.array([S[0] - E_[0], E_[1] - S[1], 0], float)
    straight = math.degrees(math.acos(np.clip(unit(up) @ f0, -1, 1))) > 150
    neutral = np.array([0, 0, 1.0]) if straight else unit(up - f0 * (up @ f0))   # the thumb side when the forearm is not turned
    return f0, neutral, straight


def posture(fr, spec, side, deep=False):
    """Forearm turn (signed, + = supination), its limit, and the wrist bend, in degrees."""
    f0, neutral, straight = arm_axes(spec, deep)
    r = unit(fr[1] - f0 * (fr[1] @ f0))
    a = math.degrees(math.atan2(np.cross(neutral, r) @ f0, neutral @ r)) * (1 if side == "r" else -1)
    lim = ROLL_MAX["supination" if a >= 0 else "pronation"] + (HANG_EXTRA if straight else 0)
    return round(a), lim, round(math.degrees(math.acos(np.clip(fr[0] @ f0, -1, 1))))


def pose(spec, side, grip, lean=0.0, hold=None):
    """One grip on one photo. grip: 'under' palm up below the book, 'lower' / 'upper' the book between thumb (front) and fingers (behind),
    'side' fingers in front at the near side edge (tried, not used), 'ball', 'handle', 'bars'.
    lean: turn of the hand in the picture, degrees; hold: where along the object the hand is (its own units)."""
    a, o = spec["arm"], spec["obj"]
    kind, px, wrist = o["kind"], a["unit"] / D.UPPER_ARM_M, a["pts"][2]
    size, f0 = D.REAL_SIZE[kind][0], arm_axes(spec)[0]
    sx = 1.0 if f0[0] >= 0 else -1.0
    z = np.array([0, 0, 1.0])
    ang = 0.0 if kind in ("trophy", "book") else -90.0 if kind == "helmet" else 0.0
    flat = rot(np.array([sx, 0, 0.0]), z, lean * sx)
    if grip == "wrap":                                 # as the user showed: the edge deep in the hand, fingers bent round onto the front cover
        f = flat * math.cos(math.radians(WRAP_DEPTH)) + z * math.sin(math.radians(WRAP_DEPTH))
        n = np.array([0, 1.0, 0]) - f * f[1]
    elif grip == "stem":                               # thumb up, palm at the side of the stem, fingers round its front
        f = flat * math.cos(math.radians(STEM_DEPTH)) + z * math.sin(math.radians(STEM_DEPTH))
        up = np.array([0, 1.0, 0])
        n = np.cross(up, f) if side == "r" else np.cross(f, up)
    elif grip in ("under", "ball"):
        f, n = flat, np.array([0, 1.0, 0])
    elif grip in ("lower", "upper"):                   # palm towards the viewer; the hand tips back so the edge sits deep in it
        g, t = rot(f0, z, lean), math.radians(TIP)
        f, n = g * math.cos(t) - z * math.sin(t), z * math.cos(t) + g * math.sin(t)
    else:
        f, n = (np.array([-0.04, -0.34, 0]) if grip == "bars" else flat), -z     # bars: along the face-mask bars
    fr = frame(f, n, side)
    if grip == "wrap":
        turn, lim, _ = posture(fr, spec, side, True)
        over = max(0, abs(turn) - lim) * (1 if turn > 0 else -1) * (1 if side == "r" else -1)
        fr = tuple(rot(v, fr[0], -over) for v in fr)
    start, limit, style, flip = (0, 5, 5), FLEX_MAX, "slab", False
    at = lambda q: [wrist[0] + q[0] * px, wrist[1] - q[1] * px]  # noqa: E731
    half = 0.06 * size
    if grip == "under":                                # lower edge on the palm, thickness between thumb and the last fingers
        style, start, limit = "under", (0, 4, 4), {k: (6, 8, 6) if k in ("index", "middle") else (75, 60, 35) for k in FINGERS}   # two below, two behind
        c = fr[0] * (0.098 + (0.028 if sx < 0 else 0) + (hold or 0) * size) + fr[2] * 0.0115 + np.array([0, LOW * size, 0])
        at_, zo = at(c), fr[1][2] * 0.015
    elif grip == "wrap":
        style, start, limit = "wrap", (0, 5, 5), (70, 80, 45)
        front = WRAP_AT * fr[0][2]                     # depth of the front cover, met by the fingers just past the knuckles
        c = fr[0] * WRAP_AT + fr[2] * 0.0115 + np.array([-sx * (0.012 + (0.013 if sx > 0 else 0)) + sx * (hold or 0) * size, LOW * size, 0])   # centred over the hand (the drawn edge is on the right)
        at_, zo = at(c), front - half
    elif grip in ("lower", "upper", "side"):
        if grip == "side":
            grab, limit = fr[0] * 0.068 + fr[2] * (0.012 + half), (25, 25, 20)
        else:
            grab, start, limit = fr[0] * SEAT + fr[2] * 0.0125 + np.array([0, 0.012 if grip == "lower" else -0.012, 0]), (0, 5, 5), (70, 80, 45)
        u = {"lower": (hold or 0, -LOW), "upper": (hold or 0, 0.5), "side": (-0.36 * sx, hold or 0)}[grip]
        at_, zo = at(grab - np.array([u[0] * size, u[1] * size, 0])), grab[2]
        flip = grip == "side" and sx < 0
    elif grip == "ball":
        style, start = "ball", (0, 5, 5)
        c = fr[0] * 0.066 + fr[2] * (0.5 * size + 0.013)
        at_, zo = at(c), c[2]
    elif grip == "stem":
        style, start, limit = "bar", (45, 45, 20), (85, 100, 60)
        b = fr[0] * 0.078 + fr[2] * 0.030
        at_, zo = at(b + np.array([0, (hold or STEM_Y) * size, 0])), b[2]
    elif grip == "bars":                               # the cross bar in the crook of the fingers, the middle upright between middle and ring finger
        style, limit = "hook", (20, 105, 60)
        start = {"index": (0, 80, 5, 11), "middle": (0, 80, 5, 13), "ring": (0, 80, 5, -13), "pinky": (0, 65, 5, -14)}
        b = fr[0] * 0.114 + fr[1] * -0.002 + fr[2] * 0.0225
        at_, zo = at(b - np.array([0.26 * size, 0.73 * size, 0])), b[2]
    else:                                              # a bar through the closed hand
        style, start, limit = "bar", (65, 75, 30), (80, 100, 55)
        b = fr[0] * 0.080 + fr[2] * 0.030
        at_, zo = at(b - np.array([-0.57 * sx * size, 0.15 * size, 0])), b[2]
    shape = spec["shape"]
    make = lambda q: Object3D(kind, [at_[0] + q[0] * px, at_[1] - q[1] * px], ang, flip, px, wrist, shape, zo + q[2])  # noqa: E731
    first = {k: (start[k] if isinstance(start, dict) else start) for k in FINGERS}
    base, bent = make(np.zeros(3)), skeleton(fr, first, [(1, 0, 0)] * 3)                # moving the hand by -q is the same as the object by q
    sunk = lambda q, ks=("palm",): sum(max(0, deepest([(a_ - q, b_ - q, ra, rb) for a_, b_, ra, rb in bent[k]], base) - SKIN) for k in ks)  # noqa: E731
    shift = np.zeros(3)
    if grip == "stem":                                 # no room to be free everywhere: the place along and out of the palm with the least overlap
        tries = [fr[0] * f_ + fr[2] * n_ + np.array([0, h_, 0]) for f_ in (0, 0.01, 0.02) for n_ in (0, 0.006, 0.012, 0.018) for h_ in (-0.009, -0.006, -0.003, 0, 0.003, 0.006, 0.009)]
        shift = min(tries, key=lambda q: sunk(q, ("palm", *FINGERS)))
    else:                                              # out of the palm (skin gives way a little)
        while sunk(shift) > 0 and np.linalg.norm(shift) < 0.02:
            shift = shift + fr[2] * 0.001
    obj = make(shift)
    at_ = [at_[0] + shift[0] * px, at_[1] - shift[1] * px]
    flex, th, touch = close_hand(fr, obj, style, start, limit, PEN_TOL, grip in ("wrap", "stem"), grip == "stem")
    parts = skeleton(fr, flex, [unit(t) for t in th])
    w = {k: v * a["unit"] / px / 2 for k, v in D.WIDTHS.items()}
    to = lambda p, zz: np.array([(p[0] - wrist[0]) / px, (wrist[1] - p[1]) / px, zz])  # noqa: E731
    # the elbow depth drawn here is fixed and differs from arm_axes; see MODERN_BASE_EVAL "One forearm" (at most 12 px in the maps)
    S, El = to(a["pts"][0], -0.10), to(a["pts"][1], -0.06)
    parts = {"arm": [(S, El, w["shoulder"], w["elbow"]), (El, np.zeros(3), w["elbow"], w["wrist"])], **parts}
    lab, dep, shade = render(parts, obj, px, wrist, shape)
    roll, lim, bend = posture(fr, spec, side, grip in ("wrap", "stem"))
    pen = {k: deepest(parts[k], obj) for k in ("arm", "palm", *FINGERS, "thumb")}
    return {"lab": lab, "shade": shade, "obj": obj, "at": [round(q, 1) for q in at_], "frame": fr, "parts": parts,
            "facts": {"side": side, "grip": grip, "turn": roll, "turn_limit": lim, "bend": bend, "inside_mm": {k: round(v * 1000, 1) for k, v in pen.items() if v > PEN_TOL + (0.002 if k == "palm" else 0.001)},
                      "touching": sorted(k for k, v in touch.items() if v), "seen": {k: int((lab == PARTS.index(k) + 1).sum()) for k in PARTS}}}


# the grip of each photo: by its pose and object, not by how an output looked (lean: degrees in the picture; hold: along the edge)
GRIPS = {"M011": ("ball",), "M016": ("ball",), "M045": ("ball",), "M017": ("stem",), "M065": ("stem",), "M070": ("bars",),
         "M020": ("wrap",), "M026": ("wrap",), "M051": ("wrap",), "M060": ("wrap",),
         "M015": ("lower",), "M073": ("lower",), "M078": ("lower", 0, 0.16), "M080": ("lower", 0, -0.25),
         "M068": ("upper",), "M029": ("upper",)}
WORDS = {"stem": "hand closed round the stem, fingers in front, thumb behind", "wrap": "lower edge deep in the hand, fingers bent round onto the front cover, thumb behind", "under": "book stands on the open palm, thumb in front", "lower": "lower edge deep in the hand, thumb in front, fingers bent round behind",
         "upper": "upper edge deep in the hand, thumb in front, fingers bent round behind", "ball": "ball rests on the open palm, thumb in front", "handle": "fingers closed round the near handle", "bars": "fingers hooked over the cross bar, between the uprights"}


def layers(i, plan):
    """The three maps of one photo with the same repaint area R: C (blob on top), G2 (object in front, thumb line), G3 (3D hand)."""
    e = plan[i]
    side = e["joints"]["side"]
    old = T.grip_layers(e, T.fixes().get(i))
    spec = {**e["spec"], "shape": old["C"]["R"].shape}
    m = pose(spec, side, *GRIPS[i])
    c0, u, shape = old["C"], spec["arm"]["unit"], old["C"]["R"].shape
    w = {k: v * u for k, v in D.WIDTHS.items()}
    arm = Y.raster(Y.arm_polys({"pts": spec["arm"]["pts"], "w": [w["shoulder"], w["elbow"], w["wrist"]]}), shape)   # the draft's own arm
    front = F.polys(spec.get("front"), shape)
    red = (m["lab"] == PARTS.index("object") + 1) & ~front
    if GRIPS[i][0] in ("stem", "bars"):                          # fingers of a closed hand lie against each other: no slits between them
        from scipy import ndimage  # noqa: PLC0415
        hand = np.isin(m["lab"], [PARTS.index(k) + 1 for k in ("palm", *FINGERS)])
        red &= ~ndimage.binary_closing(hand, iterations=max(1, round(0.004 * u / D.UPPER_ARM_M)))
        blue_extra = ndimage.binary_closing(hand, iterations=max(1, round(0.004 * u / D.UPPER_ARM_M)))
    else:
        blue_extra = np.zeros(shape, bool)
    blue = ((m["lab"] > 0) | arm | blue_extra) & ~red & ~front
    keep = c0["keep"] & ~(red | blue)
    d = E.dilation_radius(shape[1], shape[0])
    R = (c0["R"] | D.region(c0["old"], blue, m["obj"].mask & ~front, d, u, extra=F.polys(spec.get("extra"), shape))[0]) & ~keep
    maps = {}
    for a in ("C", "G2"):
        q = old[a]["map"]
        is_ = lambda col, q=q: (q == np.array(col, np.uint8)).all(-1) & c0["R"]  # noqa: E731
        maps[a] = E.layout_map(c0["src"], R, {"obj": is_(E.MAP_OBJ), "new": is_(E.MAP_ARM)})
        maps[a][is_(E.MAP_OBJ) & R] = E.MAP_OBJ
        maps[a][is_(E.MAP_ARM) & R] = E.MAP_ARM
    maps["G3"] = E.layout_map(c0["src"], R, {"obj": red, "new": blue})
    f = m["facts"]
    ys, xs = np.nonzero(m["obj"].mask)
    f["object_leaves_frame"] = bool(xs.min() == 0 or ys.min() == 0 or xs.max() == shape[1] - 1 or ys.max() == shape[0] - 1)
    f["object_at"], f["draft_at"] = m["at"], spec["obj"]["at"]
    f["hidden_by_foreground"] = int((m["obj"].mask & (front | c0["keep"])).sum())
    from fresh_run import window  # noqa: PLC0415
    x0, y0, x1, y1 = window({**c0, "R": R})
    f["thumb_width_at_model_size"] = round(2 * THUMB_R[1] * u / D.UPPER_ARM_M * math.sqrt(E.MODEL_AREA / ((x1 - x0) * (y1 - y0))), 1)
    f["problems"] = problems(f)
    return {"m": m, "src": c0["src"], "R": R, "maps": maps, "blue": blue, "red": red, "facts": f}


def problems(f):
    out = []
    if abs(f["turn"]) > f["turn_limit"]:
        out.append(f"forearm turned {f['turn']} of {f['turn_limit']}")
    if f["bend"] > BEND_MAX:
        out.append(f"wrist bent {f['bend']}")
    if f["inside_mm"]:
        out.append("overlap in mm: " + ", ".join(f"{k} {v}" for k, v in f["inside_mm"].items())
                   + (" (stem 6 cm, fist 7.5 cm)" if f["grip"] == "stem" else ""))
    if "thumb" not in f["touching"] or len(set(f["touching"]) - {"thumb"}) < 2:
        out.append("thumb and two fingers do not touch")
    if f["object_leaves_frame"]:
        out.append("the object leaves the frame")
    return out


def one(i):
    return i, layers(i, T.plan()[0])


def build():
    from multiprocessing import Pool  # noqa: PLC0415
    with Pool(4) as p:
        return dict(p.map(one, sorted(GRIPS), chunksize=1))


def sheet(a):
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415
    font, L, facts, rows = (lambda s: ImageFont.load_default(size=s)), build(), {}, []
    plan = T.plan()[0]
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    for i, q in L.items():
        f, u = q["facts"], plan[i]["spec"]["arm"]["unit"]
        facts[i] = {**f, "kind": plan[i]["spec"]["obj"]["kind"]}
        for k, v in q["maps"].items():
            Image.fromarray(v).save(OUT / "maps" / f"{i}_{k}.png")
        ys, xs = np.nonzero(q["blue"] | q["red"])
        r = max(np.ptp(xs), np.ptp(ys)) / 2 + 0.25 * u
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        box = tuple(int(v) for v in (cx - r, cy - r, cx + r, cy + r))
        g = np.argwhere(np.isin(q["m"]["lab"], [PARTS.index(k) + 1 for k in ("palm", *FINGERS, "thumb")]))
        hy, hx = g.mean(0)
        zoom = tuple(int(v) for v in (hx - 0.62 * u, hy - 0.62 * u, hx + 0.62 * u, hy + 0.62 * u))
        t = Image.new("RGB", (6 * 304, 352), "white")
        d = ImageDraw.Draw(t)
        side = {"l": "LEFT", "r": "RIGHT"}[f["side"]]
        warn = "   CHECK: " + "; ".join(f["problems"]) if f["problems"] else ""
        d.text((4, 2), f"{i} {facts[i]['kind']}: {side} hand, {WORDS[f['grip']]}. Forearm turn {abs(f['turn'])} of {f['turn_limit']} deg, wrist bend {f['bend']} deg{warn}",
               fill=(170, 30, 30) if warn else (20, 20, 20), font=font(17))
        show = shaded(q["src"], q["m"])
        for n, (im, b, name) in enumerate(((q["src"], box, "source"), (q["maps"]["C"], box, "1 today: blob"), (q["maps"]["G2"], box, "2 G2: simple thumb"),
                                           (q["maps"]["G3"], box, "3 new: 3D hand"), (show, box, "the 3D hand"), (show, zoom, "close-up"))):
            t.paste(Image.fromarray(im).crop(b).resize((300, 300), Image.LANCZOS), (n * 304, 48))
            d.text((n * 304 + 4, 27), name, fill=(90, 90, 90), font=font(15))
        rows.append(t)
    pages = []
    for s in range(0, len(rows), 4):
        o = Image.new("RGB", (6 * 304, 4 * 360 + 44), "white")
        ImageDraw.Draw(o).text((4, 8), f"3D hand maps, page {s // 4 + 1} of {(len(rows) + 3) // 4}. Fingers: yellow index, green middle, blue ring, violet little, orange thumb",
                               fill=0, font=font(20))
        for n, t in enumerate(rows[s:s + 4]):
            o.paste(t, (0, 44 + n * 360))
        o.save(OUT / f"page_{s // 4 + 1}.jpg", quality=90)
        pages.append(o)
    pages[0].save(OUT / "hand_maps.pdf", save_all=True, append_images=pages[1:], resolution=150, quality=88)
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    for i, f in facts.items():
        print(i, f["kind"], f["side"], f["grip"], "turn", f["turn"], "bend", f["bend"], "thumb px", f["thumb_width_at_model_size"], "|", "; ".join(f["problems"]) or "ok")


COL = {"arm": (120, 150, 190), "palm": (235, 200, 170), "index": (250, 190, 60), "middle": (110, 200, 90), "ring": (80, 180, 220),
       "pinky": (180, 120, 220), "thumb": (250, 110, 90), "object": (200, 60, 60)}


def shaded(src, m):
    out = (src * 0.35 + 160).astype(float)
    for k, c in COL.items():
        q = m["lab"] == PARTS.index(k) + 1
        out[q] = np.array(c) * (0.45 + 0.55 * m["shade"][q])[:, None]
    return out.astype(np.uint8)


def self_test():
    z, x, y = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    # a right palm facing the viewer, fingers up: the thumb is on the viewer's right; the left hand mirrors it
    assert np.allclose(frame(y, z, "r")[1], x) and np.allclose(frame(y, z, "l")[1], -x)
    # right forearm pointing right across the chest: thumb up is neutral, palm up is a quarter turn outwards; G2's thumb-front pinch turns it upside down
    spec = {"arm": {"pts": [[0, 0], [0, 100], [100, 100]]}}
    assert posture(frame(x, -z, "r"), spec, "r")[0] == 0 and posture(frame(x, y, "r"), spec, "r")[0] == 90
    assert abs(posture(frame(x, z, "r"), spec, "r")[0]) == 180
    mir = {"arm": {"pts": [[0, 0], [0, 100], [-100, 100]]}}
    assert posture(frame(-x, y, "l"), mir, "l")[0] == 90 and abs(posture(frame(-x, z, "l"), mir, "l")[0]) == 180
    open_, shut = (skeleton(frame(y, z, "r"), {k: (a, a, a) for k in FINGERS}, [(1, 0, 0)] * 3) for a in (0, 70))
    tip = lambda s: s["middle"][-1][1]  # noqa: E731
    assert abs(np.linalg.norm(tip(open_)) - 0.196) < 0.01 and np.linalg.norm(tip(shut)) < 0.10 and tip(shut)[2] > 0.01
    assert len([k for k in open_ if k in (*FINGERS, "thumb")]) == 5
    ball = Object3D("ball", (200, 200), 0, False, 500, (200, 200), (400, 400), 0.0)
    assert ball.depth(np.array([0, 0, 0.11]), 0.01) > 0.005 and ball.depth(np.array([0, 0, 0.125]), 0.01) == 0
    print("hand_map self-test OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.sheet:
        return sheet(a)
    ap.print_help()


if __name__ == "__main__":
    main()
