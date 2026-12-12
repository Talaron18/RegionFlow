"""E3q2 post hoc (not ruled): what the map paint in arms Q2 / QT / QE looks like.

Reads only images that already exist (no model run, CPU):
  F, Q, Q2  runs/e3/out/<id>_<arm>.png            (sitting 3 arms)
  QT, QE    the output half of runs/e3/blind4 panels, via blind4/key.json (checked identical to out/ for F)
  map, R    runs/e3/scenes/<id>/map_O.png, R_O.png   (oracle map: grey R, red object, blue new arm)

Two measures, both inside R:
1. Pairwise mean |a - b| (0-255, RGB mean) and the share of R pixels within 12 levels: which arms make
   the same image. Each contrast in the second row changes one factor: Q2 vs QE = source <-> map only,
   Q2 vs QT = the references reading the text only (F vs Q = source <-> map with everything else open).
2. Where the paint sits relative to the map's layout.
   - blueness = clip((B - max(R, G) - 50) / 80, 0, 1); redness = clip((R - max(G, B) - 60) / 80, 0, 1).
   - blue paint: share of blue mass on the map's arm, out of (map arm + map grey); the object region is left
     out, as are cases whose object is blue.
   - red paint: share on the map's object out of (object + grey); the arm region is left out, as are
     red / pink / orange objects (a correctly drawn red object is not paint).
   - Chance = the area share of that region. Cases count only with paint mass > 0.5 % of R.
   - Control: the rendered target (no paint) scores 0.4 % / 0.1 % of R.

    python bench/e3q_paint_shape.py [--figure docs/figures/e3q2_paint_shape.png]

E3t (MODERN_BASE_EVAL "E3t", rule written 2026-12-11 before any E3t image): the same blue layout share,
frozen here, ruled on the 60 new cases (cases_n.json, scenes_n) with every arm read from runs/e3/out:
    python bench/e3q_paint_shape.py --e3t          # after F (sitting 5) and Q2, QT, N exist for all 60
    python bench/e3q_paint_shape.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4j_editor import mcnemar_p  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "runs" / "e3"
OBJ, ARM = np.array((220, 30, 30)), np.array((40, 80, 230))    # e1_inpaint.MAP_OBJ / MAP_ARM
REDF, BLUEF = {"red", "pink", "orange"}, {"blue"}
ARMS = ("truth", "F", "Q", "Q2", "QT", "QE")
PAIRS = (("Q2", "QE"), ("Q2", "QT"), ("QT", "QE"), ("F", "QT"), ("F", "Q2"), ("F", "QE"), ("F", "Q"))
FIG_CASES = ("e3_003", "e3_013", "e3_045", "e3_017", "e3_029", "e3_038")


def blind4_key():
    return {(x["id"], x["arm"]): x["panel"] for x in json.loads((ROOT / "blind4" / "key.json").read_text())}


def panel_out(pid):
    im = np.asarray(Image.open(ROOT / "blind4" / f"{pid}.png").convert("RGB"))
    w = (im.shape[1] - 8) // 2                           # attach_audit.panel: caption 28 px, gap 8 px
    return im[28:, w + 8:].astype(float)


def load(cid, arm, k4, scenes="scenes"):
    if arm in ("QT", "QE") and k4 is not None:          # E3q2's QT / QE: only the blind4 panels are in the repo
        return panel_out(k4[(cid, arm)])
    if arm == "source":
        p = ROOT / scenes / cid / "source.png"
    else:
        p = ROOT / scenes / cid / "target.png" if arm == "truth" else ROOT / "out" / f"{cid}_{arm}.png"
    return np.asarray(Image.open(p).convert("RGB")).astype(float)


def layout(cid, scenes="scenes"):
    R = np.asarray(Image.open(ROOT / scenes / cid / "R_O.png")) > 0
    mp = np.asarray(Image.open(ROOT / scenes / cid / "map_O.png").convert("RGB")).astype(int)
    A = (np.abs(mp - ARM).sum(-1) < 10) & R
    O = (np.abs(mp - OBJ).sum(-1) < 10) & R
    return R, A, O, R & ~A & ~O, mp


def colour_scores(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return np.clip((b - np.maximum(r, g) - 50) / 80, 0, 1), np.clip((r - np.maximum(g, b) - 60) / 80, 0, 1)


# ---------------------------------------------------------------- E3t (pre-registered, MODERN_BASE_EVAL "E3t")
PAINT_FLOOR = 0.005    # a case counts for an arm when its blue mass on (map arm + map grey) is > 0.5 % of R
SHARE_MARGIN = 0.10    # b: the first arm's blue layout share exceeds the second's by > 0.10; c: the reverse
MIN_PAIRS = 12         # fewer cases where both arms paint: inconclusive
BEAT_BC, BEAT_P = 4, 0.05
NOEDIT_LEVEL = 8.0     # mean |out - source| inside R below this (0-255): the arm left R as it was
NOEDIT_DELTA = 12      # N with >= 12 more no-edit cases than F: N "broken without paint"


def blue_share(img, R, A, G):
    """(blue mass on map arm + grey as a fraction of R, share of it on the map arm)."""
    bl, _ = colour_scores(img)
    m = bl[A | G].sum()
    return m / R.sum(), (bl[A].sum() / m if m > 0 else 0.0)


def share_bc(x, y):
    """x, y: {case: (mass, share)} for two arms. Pairs = cases where both paint; b = x more on layout."""
    both = [k for k in x if k in y and x[k][0] > PAINT_FLOOR and y[k][0] > PAINT_FLOOR]
    b = sum(x[k][1] - y[k][1] > SHARE_MARGIN for k in both)
    c = sum(y[k][1] - x[k][1] > SHARE_MARGIN for k in both)
    return b, c, len(both)


def beats(b, c):
    return b - c >= BEAT_BC and mcnemar_p(b, c) <= BEAT_P


def reading_t(a, bb, noedit_n, noedit_f):
    """a = (b, c, pairs) for QT vs Q2; bb = (b, c, pairs) for F vs N (b: F more on layout). Returns text."""
    if a[2] < MIN_PAIRS:
        return f"INCONCLUSIVE (A: {a[2]} pairs < {MIN_PAIRS}); the line ends, no more text-access arms"
    if not beats(a[0], a[1]):
        return ("KILL: QT's layout-shaped paint vs Q2's unstructured paint does not replicate on new cases "
                "(A not passed); no more text-access arms, B not read")
    head = "A PASS: direct text access keeps the references' paint in the layout's shape (refs cut from output)"
    if noedit_n - noedit_f >= NOEDIT_DELTA:
        return head + f"; B INCONCLUSIVE: N broken without paint ({noedit_n} vs F {noedit_f} no-edit cases)"
    if bb[2] < MIN_PAIRS:
        return head + f"; B INCONCLUSIVE ({bb[2]} pairs < {MIN_PAIRS})"
    if beats(bb[0], bb[1]):
        return head + "; B PASS: also with the output open, cutting direct text access unshapes the paint"
    return head + ("; B KILL: with the output open, text that reaches the refs through the output is enough "
                   "(direct text access matters only once the output path is cut)")


def cmd_e3t():
    cases = json.loads((ROOT / "cases_n.json").read_text())["ids"]
    colour = {c: json.loads((ROOT / "scenes_n" / c / "scene.json").read_text())["colour"] for c in cases}
    arms = ("F", "Q2", "QT", "N")
    miss = [f"{c}_{a}" for c in cases for a in arms if not (ROOT / "out" / f"{c}_{a}.png").exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    S = {a: {} for a in arms}
    off = {a: [] for a in arms}
    noedit = {a: 0 for a in arms}
    for cid in cases:
        R, A, O, G, _ = layout(cid, "scenes_n")
        src = load(cid, "source", None, "scenes_n")
        for a in arms:
            img = load(cid, a, None, "scenes_n")
            noedit[a] += np.abs(img - src).mean(-1)[R].mean() < NOEDIT_LEVEL
            bl, rd = colour_scores(img)
            off[a].append(((bl[G].sum() if colour[cid] not in BLUEF else 0)
                           + (rd[G].sum() if colour[cid] not in REDF else 0)) / R.sum() * 100)
            if colour[cid] not in BLUEF:
                S[a][cid] = blue_share(img, R, A, G)
    ra, rb = share_bc(S["QT"], S["Q2"]), share_bc(S["F"], S["N"])
    for a in arms:
        painted = [v for v in S[a].values() if v[0] > PAINT_FLOOR]
        print(f"{a:3s} blue paint in {len(painted):2d}/{len(S[a])} cases, median layout share "
              f"{np.median([v[1] for v in painted]) if painted else float('nan'):.2f}; off-layout paint "
              f"{np.mean(off[a]):.2f}% of R (descriptive); no-edit {noedit[a]}")
    print(f"A  QT vs Q2: b={ra[0]} c={ra[1]} pairs={ra[2]} p={mcnemar_p(ra[0], ra[1]):.4f}")
    print(f"B  F vs N:   b={rb[0]} c={rb[1]} pairs={rb[2]} p={mcnemar_p(rb[0], rb[1]):.4f}")
    print("READING (E3t):", reading_t(ra, rb, noedit["N"], noedit["F"]))


# ---------------------------------------------------------------- E3o (pre-registered, MODERN_BASE_EVAL "E3o")
MASS_RATIO = 2.0       # b: the arm's blue mass on (map arm + grey) > 2x F's and > PAINT_FLOOR; c: the reverse


def mass_bc(x, y):
    """x, y: {case: (mass, share)}. b = x paints > MASS_RATIO times y's mass (and above the floor); c = reverse."""
    ks = [k for k in x if k in y]
    b = sum(x[k][0] > max(MASS_RATIO * y[k][0], PAINT_FLOOR) for k in ks)
    c = sum(y[k][0] > max(MASS_RATIO * x[k][0], PAINT_FLOOR) for k in ks)
    return b, c, len(ks)


def reading_o(sx, mx, ctrl, noedit):
    """sx, mx, ctrl = (b, c, n) for SX, MX, QT vs F (b: the arm has more blue paint);
    noedit = {arm: count}. Returns (per-arm calls, reading)."""
    if not beats(ctrl[0], ctrl[1]):
        return {}, "VOID: the positive control QT vs F does not rise on this measure; nothing is read"
    call = {}
    for arm, (b, c, _) in (("SX", sx), ("MX", mx)):
        if noedit[arm] - noedit["F"] >= NOEDIT_DELTA:
            call[arm] = "inconclusive (broken without paint)"
        elif beats(b, c):
            call[arm] = "raises"
        elif beats(c, b):
            call[arm] = "lowers (note: this measure is weak on decreases)"
        else:
            call[arm] = "no detected rise"
    up = [a for a in ("SX", "MX") if call[a] == "raises"]
    if any(v.startswith("inconclusive") for v in call.values()) and len(up) < 2:
        return call, "INCONCLUSIVE: an arm without a rise left R unedited; the line ends"
    if up == ["SX", "MX"]:
        return call, "PASS (both): either reference losing the output alone raises the paint"
    if up == ["SX"]:
        return call, "PASS (SX): the source's read of the output carries QT's rise; the map's does not"
    if up == ["MX"]:
        return call, "PASS (MX): the map's read of the output carries QT's rise; the source's does not"
    return call, ("KILL: neither single read raises the paint; QT's rise needs both cut, or needs them together "
                  "with the source <-> map cut. No further output-access splits")


def cmd_e3o():
    cases = json.loads((ROOT / "cases_n.json").read_text())["ids"]
    colour = {c: json.loads((ROOT / "scenes_n" / c / "scene.json").read_text())["colour"] for c in cases}
    arms = ("F", "QT", "N", "SX", "MX")
    miss = [f"{c}_{a}" for c in cases for a in arms if not (ROOT / "out" / f"{c}_{a}.png").exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    S = {a: {} for a in arms}
    noedit = {a: 0 for a in arms}
    for cid in cases:
        R, A, O, G, _ = layout(cid, "scenes_n")
        src = load(cid, "source", None, "scenes_n")
        for a in arms:
            img = load(cid, a, None, "scenes_n")
            noedit[a] += np.abs(img - src).mean(-1)[R].mean() < NOEDIT_LEVEL
            if colour[cid] not in BLUEF:
                S[a][cid] = blue_share(img, R, A, G)
    r = {a: mass_bc(S[a], S["F"]) for a in ("QT", "N", "SX", "MX")}
    for a in arms:
        painted = [v for v in S[a].values() if v[0] > PAINT_FLOOR]
        print(f"{a:3s} median blue mass {np.median([v[0] for v in S[a].values()]) * 100:.2f}% of R; paints "
              f"{len(painted):2d}/{len(S[a])}; median layout share "
              f"{np.median([v[1] for v in painted]) if painted else float('nan'):.2f}; no-edit {noedit[a]}")
    for a in ("QT", "N", "SX", "MX"):
        b, c, n = r[a]
        tag = " (positive control)" if a == "QT" else " (descriptive)" if a == "N" else ""
        print(f"{a:3s} vs F, more paint: b={b} c={c} of {n} p={mcnemar_p(b, c):.4f}{tag}")
    for a in ("SX", "MX"):
        b, c, n = share_bc(S["F"], S[a])
        print(f"{a:3s} layout share, F more on layout: b={b} c={c} pairs={n} (descriptive)")
    call, text = reading_o(r["SX"], r["MX"], r["QT"], noedit)
    print("CALLS:", call)
    print("READING (E3o):", text)


GREY_SAT = 14          # E3o post hoc (descriptive, written after viewing the E3o crops): flat grey / white


def grey_mass(img, src, R, G):
    """Flat grey or white (max - min channel < GREY_SAT) on the map's grey region where the source had colour,
    as a fraction of R. Map grey paint (the R halo) is invisible to the blue measure."""
    grey = (np.ptp(img, -1) < GREY_SAT) & (np.ptp(src, -1) >= GREY_SAT)
    return grey[G].sum() / R.sum()


def cmd_e3o_grey():
    """Post hoc, not ruled (MODERN_BASE_EVAL "E3o — result"): b = arm > 2x F's grey mass and > 2 % of R."""
    cases = json.loads((ROOT / "cases_n.json").read_text())["ids"]
    arms = ("F", "Q", "QT", "N", "SX", "MX", "truth")
    g = {a: {} for a in arms}
    for cid in cases:
        R, A, O, G, _ = layout(cid, "scenes_n")
        src = load(cid, "source", None, "scenes_n")
        for a in arms:
            img = np.asarray(Image.open(ROOT / "scenes_n" / cid / "target.png").convert("RGB")).astype(float) \
                if a == "truth" else load(cid, a, None, "scenes_n")
            g[a][cid] = grey_mass(img, src, R, G)
    for a in arms:
        v = np.array(list(g[a].values()))
        line = f"{a:5s} grey on map grey: median {np.median(v) * 100:.1f}% of R, > 5% in {(v > .05).sum()}/60"
        if a != "F":
            b = sum(g[a][k] > max(2 * g["F"][k], .02) for k in cases)
            c = sum(g["F"][k] > max(2 * g[a][k], .02) for k in cases)
            line += f"; vs F more grey b={b} c={c} p={mcnemar_p(b, c):.4f}"
        print(line)


def self_test():
    src = np.zeros((4, 4, 3))
    src[..., 0] = 200
    img = src.copy()
    img[:2] = 128
    R = np.ones((4, 4), bool)
    G = R.copy()
    G[:, 2:] = False
    assert abs(grey_mass(img, src, R, G) - 4 / 16) < 1e-9
    # E3o
    ok, z = (22, 3, 58), {"F": 1, "SX": 1, "MX": 1}
    assert reading_o((14, 2, 58), (3, 3, 58), ok, z)[1].startswith("PASS (SX)")
    assert reading_o((3, 3, 58), (14, 2, 58), ok, z)[1].startswith("PASS (MX)")
    assert reading_o((14, 2, 58), (12, 1, 58), ok, z)[1].startswith("PASS (both)")
    k = reading_o((5, 2, 58), (1, 9, 58), ok, z)
    assert k[1].startswith("KILL") and k[0]["MX"].startswith("lowers") and k[0]["SX"] == "no detected rise"
    assert reading_o((8, 2, 58), (3, 3, 58), ok, z)[1].startswith("KILL")           # p(8, 2) = .11
    assert reading_o((14, 2, 58), (3, 3, 58), (5, 3, 58), z)[1].startswith("VOID")
    assert reading_o((3, 3, 58), (3, 3, 58), ok, {"F": 1, "SX": 13, "MX": 1})[1].startswith("INCONCLUSIVE")
    assert reading_o((14, 2, 58), (3, 3, 58), ok, {"F": 1, "SX": 1, "MX": 12})[1].startswith("PASS (SX)")  # 11 more
    assert reading_o((3, 3, 58), (12, 1, 58), ok, {"F": 1, "SX": 13, "MX": 1})[1].startswith("INCONCLUSIVE")
    assert reading_o((12, 1, 58), (12, 1, 58), ok, {"F": 1, "SX": 1, "MX": 1})[1].startswith("PASS (both)")
    x = {"a": (0.02, 0), "b": (0.004, 0), "c": (0.009, 0), "d": (0.0, 0)}
    y = {"a": (0.009, 0), "b": (0.0, 0), "c": (0.0, 0), "d": (0.03, 0)}
    assert mass_bc(x, y) == (2, 1, 4)      # a: .02 > .018; b: under the floor; c: .009 > .005; d: reverse
    assert reading_t((28, 6, 34), (20, 2, 26), 0, 0).startswith("A PASS") and "B PASS" in reading_t(
        (28, 6, 34), (20, 2, 26), 0, 0)
    assert "B KILL" in reading_t((28, 6, 34), (4, 3, 26), 0, 0)
    assert reading_t((5, 2, 30), (20, 2, 26), 0, 0).startswith("KILL")           # A fails: B never read
    assert reading_t((9, 1, 11), (20, 2, 26), 0, 0).startswith("INCONCLUSIVE")   # too few A pairs
    assert "B INCONCLUSIVE" in reading_t((28, 6, 34), (9, 0, 11), 0, 0)          # too few B pairs
    assert "broken without paint" in reading_t((28, 6, 34), (20, 2, 26), 14, 2)
    assert "B PASS" in reading_t((28, 6, 34), (20, 2, 26), 13, 2)                # 11 more no-edit: guard not hit
    assert not beats(5, 2) and not beats(8, 2) and beats(9, 1) and beats(8, 0)    # p(8, 2) = .11
    # share_bc: floor and margin
    x = {"a": (0.02, 0.6), "b": (0.02, 0.3), "c": (0.001, 0.9), "d": (0.02, 0.5)}
    y = {"a": (0.02, 0.2), "b": (0.02, 0.5), "c": (0.02, 0.1), "d": (0.02, 0.45)}
    assert share_bc(x, y) == (1, 1, 3)
    # blue_share on a synthetic layout: map-blue paint on the arm only -> share 1; spread evenly -> area share
    R = np.ones((10, 10), bool)
    A = np.zeros_like(R)
    A[:, :3] = True
    G = R & ~A
    img = np.full((10, 10, 3), 120.0)
    img[A] = ARM
    m, sh = blue_share(img, R, A, G)
    assert abs(sh - 1) < 1e-9 and abs(m - 0.3) < 1e-9
    img[:] = ARM
    assert abs(blue_share(img, R, A, G)[1] - 0.3) < 1e-9
    img[:] = 120
    assert blue_share(img, R, A, G) == (0.0, 0.0)
    print("SELF-TEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure")
    ap.add_argument("--e3t", action="store_true", help="the pre-registered E3t rule on cases_n")
    ap.add_argument("--e3o", action="store_true", help="the pre-registered E3o rule on cases_n")
    ap.add_argument("--e3o-grey", action="store_true", help="E3o post hoc grey-halo measure (descriptive)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.e3t:
        return cmd_e3t()
    if a.e3o:
        return cmd_e3o()
    if a.e3o_grey:
        return cmd_e3o_grey()
    cases = json.loads((ROOT / "cases.json").read_text())["ids"]
    k4 = blind4_key()
    for cid in cases[:3]:                                # the panel crop is exact: blind4's F == out/F
        assert np.array_equal(panel_out(k4[(cid, "F")]), load(cid, "F", k4)), f"{cid}: blind4 F panel != out/F"
    colour = {c: json.loads((ROOT / "scenes" / c / "scene.json").read_text())["colour"] for c in cases}
    dist = {p: [] for p in PAIRS}
    near = {p: [] for p in PAIRS}
    stat = {arm: {"b": [], "r": []} for arm in ARMS}
    for cid in cases:
        R, A, O, G, _ = layout(cid)
        ims = {arm: load(cid, arm, k4) for arm in ARMS}
        for p, q in PAIRS:
            d = np.abs(ims[p] - ims[q]).mean(-1)[R]
            dist[(p, q)].append(d.mean())
            near[(p, q)].append((d < 12).mean())
        for arm in ARMS:
            bl, rd = colour_scores(ims[arm])
            if colour[cid] not in BLUEF:
                stat[arm]["b"].append((cid, bl[A | G].sum() / R.sum(), bl[A].sum() / max(bl[A | G].sum(), 1e-6),
                                       A.sum() / (A | G).sum()))
            if colour[cid] not in REDF:
                stat[arm]["r"].append((cid, rd[O | G].sum() / R.sum(), rd[O].sum() / max(rd[O | G].sum(), 1e-6),
                                       O.sum() / (O | G).sum()))
    print("1. same image? mean |a-b| inside R (0-255), share of R within 12 levels")
    for p in PAIRS:
        print(f"   {p[0]:>3} vs {p[1]:<3} {np.mean(dist[p]):5.1f}   {np.mean(near[p]) * 100:4.0f}%")
    closer = sum(x < y for x, y in zip(dist[("Q2", "QE")], dist[("Q2", "QT")]))
    print(f"   Q2 closer to QE than to QT in {closer}/{len(cases)} cases")
    for c, name in (("b", "blue paint on the map's arm (blue objects left out)"),
                    ("r", "red paint on the map's object (red/pink/orange objects left out)")):
        print(f"2{c}. {name}: median share on layout vs chance (area), cases with paint > 0.5% of R")
        for arm in ARMS:
            rows = [x for x in stat[arm][c] if x[1] > 0.005]
            mass = np.mean([x[1] for x in stat[arm][c]]) * 100
            if rows:
                sh, ar = np.array([x[2] for x in rows]), np.array([x[3] for x in rows])
                print(f"   {arm:5s} mass {mass:4.1f}% of R  painted {len(rows):2d}/{len(stat[arm][c])}  "
                      f"share {np.median(sh):.2f} vs chance {np.median(ar):.2f}  above chance {(sh > ar).sum()}/{len(rows)}")
            else:
                print(f"   {arm:5s} mass {mass:4.1f}% of R  painted  0/{len(stat[arm][c])}")
        qt = {x[0]: x for x in stat["QT"][c] if x[1] > 0.005}
        q2 = {x[0]: x for x in stat["Q2"][c] if x[1] > 0.005}
        both = sorted(set(qt) & set(q2))
        print(f"   QT share > Q2 share in {sum(qt[k][2] > q2[k][2] for k in both)}/{len(both)} cases where both paint")
    if a.figure:
        cols = ("map", "F", "Q2", "QT", "QE")
        rows = []
        for cid in FIG_CASES:
            R, _, _, _, mp = layout(cid)
            ys, xs = np.where(R)
            y0, y1 = max(ys.min() - 20, 0), min(ys.max() + 20, R.shape[0])
            x0, x1 = max(xs.min() - 20, 0), min(xs.max() + 20, R.shape[1])
            tiles = []
            for arm in cols:
                im = mp.astype(np.uint8) if arm == "map" else load(cid, arm, k4).astype(np.uint8)
                t = Image.fromarray(im[y0:y1, x0:x1])
                s = 230 / t.height
                tiles.append(t.resize((int(t.width * s), 230)))
            cw = max(t.width for t in tiles)
            row = Image.new("RGB", (len(cols) * (cw + 6), 248), "white")
            dr = ImageDraw.Draw(row)
            for j, (arm, t) in enumerate(zip(cols, tiles)):
                row.paste(t, (j * (cw + 6), 18))
                dr.text((j * (cw + 6) + 2, 3), f"{cid}  {arm}", fill=(0, 0, 0))
            rows.append(row)
        W = max(r.width for r in rows)
        fig = Image.new("RGB", (W, sum(r.height for r in rows)), "white")
        y = 0
        for r in rows:
            fig.paste(r, (0, y))
            y += r.height
        fig.save(a.figure)
        print(f"-> {a.figure}")


if __name__ == "__main__":
    main()
