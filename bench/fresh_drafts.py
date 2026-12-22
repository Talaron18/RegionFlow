"""Masks and drafts for the fresh photos (runs/fresh/drafts, map_design.md section 7). CPU. No model output is used.

bench/fresh_specs.json, per photo, in source pixels:
  old : polygons around everything that has to leave: the whole visible arm with sleeve, wrist and fingers, and any
        held item that leaves. If the arm stays (S...), only the open hand.
  arm : the new arm {"pts": [shoulder, elbow, wrist], "hand", "unit"}; unit = its upper arm seen side on, in px
  obj : {"kind", "at", "angle", "flip"}; widths and the object's size come from the frozen rule (bench/drafts.py)
  keep (optional) : polygons that must stay as they are (faces, the other arm, other people, things in front): taken
                    out of R, except where the old arm, the new arm or the object lies, so the source is restored there
  front (optional): things in FRONT of the arm (another hand, a head): cut out of the old arm, the new arm, the object
                    and R, so the arm passes behind them and they are restored
  extra (optional): polygons added to R only (a cast shadow of the old arm)

    python bench/fresh_drafts.py [--ids M007 ...]    # runs/fresh/drafts/maps + review_<k>.jpg
    python bench/fresh_drafts.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafts as D  # noqa: E402

ROOT, SPECS = Path("runs/fresh/drafts"), Path("bench/fresh_specs.json")
OUT = ROOT / "maps"


def polys(ps, shape):
    from e1y_maps import raster  # noqa: PLC0415
    return raster([[tuple(p) for p in q] for q in ps], shape) if ps else np.zeros(shape, bool)


def build(case, spec):
    """All layers of one photo, from its spec and the frozen rule. No perturbation (the spec is hand-made)."""
    from PIL import Image  # noqa: PLC0415

    from e1_inpaint import dilation_radius  # noqa: PLC0415
    src = np.asarray(Image.open(case["image"]).convert("RGB"))
    H, W = src.shape[:2]
    front = polys(spec.get("front"), (H, W))
    old, unit = polys(spec["old"], (H, W)) & ~front, spec["arm"]["unit"]
    new, obj = (q & ~front for q in D.draft(spec, (H, W)))
    R, _, _ = D.region(old, new, obj, dilation_radius(W, H), unit, extra=polys(spec.get("extra"), (H, W)))
    raw = polys(spec.get("keep"), (H, W))
    keep = (raw & ~(old | new | obj)) | front
    R = R & ~keep
    grey, yel, y = D.draft_maps(src, R, new, obj, old, unit, keep)
    return {"src": src, "old": old, "new": new, "obj": obj, "R": R, "keep": keep, "covered": raw & (new | obj), "grey": grey, "yellow": yel, "y": y}


def problems(case, spec, m):
    """Things a person should look at; none is decided here."""
    out, a = [], spec["arm"]
    x, y = case["old_hand_xy"]
    if not m["old"][int(y), int(x)]:
        out.append("the marked hand point is outside the old mask")
    if (m["old"] & ~m["R"]).any():
        out.append("R misses part of the old mask")
    for n, (p, q) in {"upper arm": (a["pts"][0], a["pts"][1]), "forearm": (a["pts"][1], a["pts"][2])}.items():
        if math.dist(p, q) > 1.12 * a["unit"]:
            out.append(f"{n} longer than the unit allows")
    H, W = m["R"].shape
    if m["obj"][0].any() or m["obj"][-1].any() or m["obj"][:, 0].any() or m["obj"][:, -1].any():
        out.append("the object leaves the frame")
    ys, xs = np.nonzero(m["obj"])
    gap = min(xs.min(), ys.min(), W - 1 - xs.max(), H - 1 - ys.max())
    if 0 < gap < 0.015 * math.hypot(W, H):
        out.append(f"the object is {gap} px from the frame")
    for q in spec["old"]:
        if len({tuple(p) for p in q}) < len(q):
            out.append("the old outline visits a point twice")
    free = (m["old"] & ~(m["new"] | m["obj"])).sum() / max(1, m["old"].sum())
    if case["repose"] and free < 0.4:
        out.append(f"only {free:.0%} of the old arm is vacated: removal is hard to judge")
    return out


def sheet(rows, path):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    ims = []
    for label, tiles in rows:
        h = 400
        t = [Image.fromarray(q).resize((max(1, int(q.shape[1] * h / q.shape[0])), h)) for q in tiles]
        o = Image.new("RGB", (max(500, sum(q.width + 5 for q in t)), h + 16), "white")
        ImageDraw.Draw(o).text((3, 2), label, fill=(0, 0, 0))
        x = 0
        for q in t:
            o.paste(q, (x, 16))
            x += q.width + 5
        ims.append(o)
    o = Image.new("RGB", (max(q.width for q in ims), sum(q.height for q in ims)), "white")
    y = 0
    for q in ims:
        o.paste(q, (0, y))
        y += q.height
    o.save(path, quality=90)


def main():
    from PIL import Image  # noqa: PLC0415

    from e1_inpaint import crop_window, disk_dilate  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the frozen drawing rule changed")
    cases = {c["id"]: c for c in json.loads((ROOT / "cases.json").read_text())["cases"]}
    specs = json.loads(SPECS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rows, notes, checks = [], {}, {}
    for i in [i for i in cases if i in specs and (not a.ids or i in a.ids)]:
        c, m = cases[i], build(cases[i], specs[i])
        for k in ("old", "new", "obj", "R"):
            Image.fromarray(m[k].astype(np.uint8) * 255).save(OUT / f"{i}_{k}.png")
        notes[i] = problems(c, specs[i], m)
        free = m["old"] & ~(m["new"] | m["obj"])
        checks[i] = {"group": c["group"], "notes": notes[i], "old_px": int(m["old"].sum()),
                     "old_vacated": round(float(free.sum() / m["old"].sum()), 3), "yellow_px": int(m["y"].sum()),
                     "protected_px": int(m["keep"].sum()), "protected_but_covered_px": int(m["covered"].sum()),
                     "yellow_empty": not m["y"].any(), "R_frac": round(float(m["R"].mean()), 4)}
        x0, y0, x1, y1 = crop_window([m["R"]], m["R"].shape)
        lined = m["src"].copy()
        w = max(2, lined.shape[1] // 400)
        lined[m["old"] & disk_dilate(~m["old"], w)] = (255, 220, 0)
        lined[m["R"] & disk_dilate(~m["R"], w)] = (0, 230, 230)
        rows.append((f"{i}  {c['target']}  ->  {c['suggested_pose']} {specs[i]['obj']['kind']}   {'; '.join(notes[i])}",
                     [q[y0:y1, x0:x1] for q in (m["src"], lined, m["grey"], m["yellow"])]))
        print(i, notes[i] or "ok")
    if not a.ids:
        (ROOT / "drafts_check.json").write_text(json.dumps({"rule_sha": D.RULE_SHA, "photos": checks}, indent=1))
    for k in range(0, len(rows), 5):
        sheet(rows[k:k + 5], ROOT / f"review_{k // 5 + 1:02d}.jpg")
    print(f"{len(rows)} photos -> {ROOT}/review_*.jpg (source | old mask yellow, R cyan | grey draft | yellow draft)")


def self_test():
    m = polys([[[2, 2], [10, 2], [10, 10], [2, 10]]], (20, 20))
    assert m[5, 5] and not m[15, 15] and not polys(None, (5, 5)).any()
    cases = {c["id"]: c for c in json.loads((ROOT / "cases.json").read_text())["cases"]}
    specs = json.loads(SPECS.read_text())
    assert set(specs) <= set(cases)
    for i, s in specs.items():
        assert s["obj"]["kind"] in D.REAL_SIZE and len(s["arm"]["pts"]) == 3 and s["old"], i
    i = next(iter(specs))
    s = json.loads(json.dumps(specs[i]))
    H, W = cases[i]["height"], cases[i]["width"]
    s["keep"] = [[[0, 0], [W, 0], [W, H], [0, H]]]
    m = build(cases[i], s)
    s["front"] = s.pop("keep")
    assert not build(cases[i], s)["R"].any() and not build(cases[i], s)["new"].any(), "front hides everything"
    assert (m["R"] == (m["old"] | m["new"] | m["obj"])).all() and (m["grey"][~m["R"]] == m["src"][~m["R"]]).all(), "keep"
    print("fresh_drafts self-test OK")


if __name__ == "__main__":
    main()
