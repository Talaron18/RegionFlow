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
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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


def load(cid, arm, k4):
    if arm in ("QT", "QE"):
        return panel_out(k4[(cid, arm)])
    p = ROOT / "scenes" / cid / "target.png" if arm == "truth" else ROOT / "out" / f"{cid}_{arm}.png"
    return np.asarray(Image.open(p).convert("RGB")).astype(float)


def layout(cid):
    R = np.asarray(Image.open(ROOT / "scenes" / cid / "R_O.png")) > 0
    mp = np.asarray(Image.open(ROOT / "scenes" / cid / "map_O.png").convert("RGB")).astype(int)
    A = (np.abs(mp - ARM).sum(-1) < 10) & R
    O = (np.abs(mp - OBJ).sum(-1) < 10) & R
    return R, A, O, R & ~A & ~O, mp


def colour_scores(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return np.clip((b - np.maximum(r, g) - 50) / 80, 0, 1), np.clip((r - np.maximum(g, b) - 60) / 80, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure")
    a = ap.parse_args()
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
