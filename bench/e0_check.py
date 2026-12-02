"""E0 checks, on what bench/e0_render.py wrote (CPU, no Blender). Pass rule (NEXT_STAGE.md §5,
E0): every check below passes on one scene AND the user has viewed the images
(`--sheet` writes a contact sheet with joints drawn).

    python bench/e0_check.py runs/e0 [--sheet]

Checks, per state (before / after):
  ids      every non-black pixel of <state>_id.png decodes to a palette colour (<= 0.1% unknown)
  amodal   each part's visible pixels lie inside its amodal mask (>= 98%, 1 px tolerance)
  limbs    each person has 2 upper arms, 2 forearms, 2 hands (amodal mask non-empty)
  joints   a joint marked visible lands on a pixel of its own person (5 px radius)
  graph    rules: every part is part_of an instance; each sleeve part is attached_to its arm
           part; holds edges only in `after`, from char_2.hand_L to flag_1.handle
  hold     (after) the handle's amodal mask touches char_2's left-hand mask and no other hand
  grip     (after) the pole axis passes within 1.5 cm of the fist centre (3D, from the rig);
           added 2026-12-02 after the user's run: `hold` passed while the pole ran beside the fist
  pair     pixels whose part-ID label changes between before and after lie inside
           R = dilate(moved parts' amodal masks in either state, 15 px): >= 99%;
           RGB-only changes outside R (label unchanged) are cast shadows — on the floor or on
           other people — reported and written to pair_shadow.png (they belong in R, §3.4)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SIDES = ("L", "R")


def load(p):
    from PIL import Image  # noqa: PLC0415
    return np.asarray(Image.open(p).convert("RGB")).astype(int)


def mask(p):
    from PIL import Image  # noqa: PLC0415
    return np.asarray(Image.open(p).convert("L")) >= 128


def dilate(m, r):
    """Disk dilation without wrap-around at the image border."""
    H, W = m.shape
    p = np.pad(m, r)
    out = np.zeros_like(m)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= p[r + dy:r + dy + H, r + dx:r + dx + W]
    return out


def decode(idmap, pal, tol=3):
    keys = list(pal)
    cols = np.array([pal[k] for k in keys])
    d = np.abs(idmap[:, :, None, :] - cols[None, None]).max(-1)       # H W K
    best = d.argmin(-1)
    ok = d.min(-1) <= tol
    black = idmap.max(-1) <= tol
    lab = np.where(ok, best, -1)
    lab[black] = -2
    return keys, lab


def check_state(d: Path, state, pal, results):
    g = json.loads((d / f"{state}_graph.json").read_text())
    idmap = load(d / f"{state}_id.png")
    keys, lab = decode(idmap, pal)
    nonblack = lab != -2
    unknown = (lab == -1).sum() / max(1, nonblack.sum())
    results.append((state, "ids", unknown <= 0.001, f"unknown {unknown:.4%} of non-black pixels"))
    masks = {p.stem: mask(p) for p in (d / "masks" / state).glob("*.png")}
    bad = []
    for i, k in enumerate(keys):
        v = lab == i
        if v.sum() == 0:
            continue
        if k not in masks:
            bad.append(f"{k}: visible but no amodal mask")
            continue
        inside = (v & dilate(masks[k], 1)).sum() / v.sum()
        if inside < 0.98:
            bad.append(f"{k}: {inside:.1%}")
    results.append((state, "amodal", not bad, "; ".join(bad[:5]) or "all visible ⊆ amodal"))
    insts = [i for i in g["instances"] if i.startswith("char_")]
    miss = [f"{i}.{p}_{s}" for i in insts for p in ("upper_arm", "forearm", "hand") for s in SIDES
            if not masks.get(f"{i}.{p}_{s}", np.zeros(1, bool)).any()]
    results.append((state, "limbs", not miss, ", ".join(miss) or "2 upper arms, forearms, hands each"))
    inst_of = {i: k.split(".")[0] for i, k in enumerate(keys)}
    jbad = []
    for j in g["joints"]:
        if not j["visible"]:
            continue
        x, y = int(round(j["xy"][0])), int(round(j["xy"][1]))
        win = lab[max(0, y - 5):y + 6, max(0, x - 5):x + 6]
        own = {inst_of[int(v)] for v in np.unique(win) if v >= 0}
        if j["instance"] not in own:
            jbad.append(f"{j['instance']}.{j['joint']}")
    nv = sum(j["visible"] for j in g["joints"])
    results.append((state, "joints", not jbad, f"{nv} visible; off-person: {', '.join(jbad) or 'none'}"))
    e = g["edges"]
    part_keys = {p["key"] for p in g["parts"]}
    no_owner = [k for k in part_keys if not any(x["type"] == "part_of" and x["a"] == k
                                                and x["b"] == k.split(".")[0] for x in e)]
    sleeves = [p["key"] for p in g["parts"] if p["kind"] == "cloth" and p["part"] in ("upper_arm", "forearm")]
    unattached = [k for k in sleeves if not any(x["type"] == "attached_to" and x["a"] == k for x in e)]
    holds = [(x["a"], x["b"]) for x in e if x["type"] == "holds"]
    want = [("char_2.hand_L", "flag_1.handle")] if state == "after" else []
    gok = not no_owner and not unattached and holds == want
    results.append((state, "graph", gok, f"no owner {no_owner[:3]}, sleeves unattached "
                    f"{unattached[:3]}, holds {holds}"))
    if state == "after":
        h = masks.get("flag_1.handle")
        hands = {k: m for k, m in masks.items() if k.endswith(("hand_L", "hand_R")) and ".shirt." not in k}
        touch = sorted(k for k, m in hands.items() if h is not None and (dilate(h, 3) & m).any())
        results.append((state, "hold", touch == ["char_2.hand_L"], f"handle touches {touch}"))
        gr = g.get("grip", {}).get("axis_to_fist_centre_m")
        results.append((state, "grip", gr is not None and gr <= 0.015,
                        f"pole axis to fist centre {gr} m (<= 0.015 m: the pole is inside the fist)"))
    return masks


def check_pair(d: Path, mb, ma, pal, results):
    """Geometry vs shading. A pixel whose part-ID label differs between the two ID maps is a
    geometry change and must lie in R; a pixel whose RGB changes while its label stays the
    same is a shading change (cast shadows, incl. on other people) — reported, saved to
    pair_shadow.png (NEXT_STAGE §3.4: R must include shadows)."""
    from PIL import Image  # noqa: PLC0415
    a, b = load(d / "before_rgb.png"), load(d / "after_rgb.png")
    _, la = decode(load(d / "before_id.png"), pal)
    _, lb = decode(load(d / "after_id.png"), pal)
    geom = la != lb
    rgb_changed = np.abs(a - b).max(-1) > 24
    moved = set()
    for k in set(mb) | set(ma):
        x, y = mb.get(k), ma.get(k)
        if x is None or y is None or (x ^ y).sum() > 20:
            moved.add(k)
    R = np.zeros(geom.shape, bool)
    for k in moved:
        for m in (mb.get(k), ma.get(k)):
            if m is not None:
                R |= m
    R = dilate(R, 15)
    frac = (geom & R).sum() / max(1, geom.sum())
    shade = rgb_changed & ~geom & ~R
    Image.fromarray(shade.astype(np.uint8) * 255).save(d / "pair_shadow.png")
    results.append(("pair", "pair", frac >= 0.99, f"{frac:.1%} of part-label changes inside R; "
                    f"shading-only changes outside R (shadows): {int(shade.sum())} px "
                    f"(moved parts: {sorted(moved)})"))
    return R, geom | (rgb_changed & ~R)


def sheet(d: Path, R, changed):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    tiles = []
    for state in ("before", "after"):
        g = json.loads((d / f"{state}_graph.json").read_text())
        for kind in ("rgb", "id"):
            im = Image.open(d / f"{state}_{kind}.png").convert("RGB")
            dr = ImageDraw.Draw(im)
            for j in g["joints"]:
                x, y = j["xy"]
                c = (0, 255, 0) if j["visible"] else (255, 0, 0)
                dr.ellipse((x - 3, y - 3, x + 3, y + 3), outline=c, width=2)
            tiles.append(im)
    a = np.asarray(tiles[2]).copy()
    a[R & ~changed] = (a[R & ~changed] * 0.6 + np.array([0, 90, 0])).astype(np.uint8)
    a[changed] = (255, 0, 255)
    tiles.append(Image.fromarray(a))
    W, H = tiles[0].size
    out = Image.new("RGB", (W * 3, H * 2), "white")
    for i, t in enumerate(tiles):
        out.paste(t, ((i % 3) * W, (i // 3) * H))
    out.save(d / "e0_sheet.png")
    print(f"sheet -> {d / 'e0_sheet.png'} (joints: green visible, red hidden; last tile: "
          f"changed pixels magenta, R green)")


def self_test():
    m = np.zeros((10, 12), bool)
    m[0, 5] = True
    d = dilate(m, 2)
    assert d[2, 5] and d[0, 3] and not d[9, 5] and not d[3, 5], "dilate wraps or is wrong"
    assert dilate(m, 0).sum() == 1
    print("SELF-TEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    d = Path(a.out)
    pal = {k: tuple(v) for k, v in json.loads((d / "palette.json").read_text()).items()}
    results = []
    mb = check_state(d, "before", pal, results)
    ma = check_state(d, "after", pal, results)
    R, changed = check_pair(d, mb, ma, pal, results)
    for state, name, ok, msg in results:
        print(f"{'PASS' if ok else 'FAIL'}  {state:<6} {name:<7} {msg}")
    print("ALL CHECKS PASS (now view the sheet)" if all(r[2] for r in results)
          else "SOME CHECKS FAIL")
    if a.sheet:
        sheet(d, R, changed)


if __name__ == "__main__":
    main()
