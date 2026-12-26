"""E1 preparation (MODERN_BASE_EVAL.md, "E1 — region + zero-shot inpaint").

    # 1. freeze the case list, write tagging sheets + tag template + one layered file per case
    python bench/e1_prep.py --prepare
    # 2. user: fill runs/e1/tags.json  ("repose": true / false), from runs/e1/sheets/*.png
    # 3. user: open runs/e1/layers/<n>_<id>.ora in Krita (or GIMP), paint on the empty
    #    layers obj / new / old / extra (any colour, opaque brush), save as .ora (same name)
    # 4. check what was drawn
    python bench/e1_prep.py --check

Cases: the 30 arm-T hold cases Sa2VA aimed (cls "target"), airforce excluded; frozen
into runs/e1/cases.json by --prepare (with the case file's sha256), never recomputed after.

Layers (OpenRaster: a zip of PNG layers that Krita and GIMP open and save with names kept):
  obj    where the new object goes (its whole footprint, generously)
  new    the named hand (+ forearm / sleeve if it moves) in its final position
  old    hand / arm pixels that must disappear            (repose only; else leave empty)
  extra  discs on every joint that moves + cast shadows   (repose only; else leave empty)
  guide  green box on the target person (not read)
  source the image (locked, not read)
A pixel belongs to a layer where that layer's alpha >= 128.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

CASES = "bench/attach_cases.json"
AIM = "runs/fresh/attach_sa2va.jsonl"
OUT = Path("runs/e1")
EXCLUDED = {"T-airforce-flag"}   # instruction error (user, 2026-11-20)
LAYERS = ("obj", "new", "old", "extra")
REQUIRED = {False: ("obj", "new"), True: ("obj", "new", "old", "extra")}


def hold_cases():
    aim = {}
    for line in Path(AIM).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            aim[r["id"]] = r["cls"]
    return [c for c in json.loads(Path(CASES).read_text())
            if c["edit_kind"] == "attach" and c.get("attach_kind") == "hold"
            and aim.get(c["id"]) == "target" and c["id"] not in EXCLUDED]


def stem(n, cid):
    return f"{n:02d}_{cid}"


# ---------- OpenRaster ----------
def _png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def write_ora(path: Path, source, target_box):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    w, h = source.size
    guide = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(guide).rectangle(target_box, outline=(0, 255, 0, 255),
                                    width=max(2, w // 400))
    empty = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # stack.xml lists the top layer first
    stack = [(n, empty, "visible", "false") for n in LAYERS]
    stack += [("guide", guide, "visible", "true"), ("source", source.convert("RGBA"),
                                                   "visible", "true")]
    xml = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<image version="0.0.3" w="{w}" h="{h}">', "<stack>"]
    for i, (name, _, vis, locked) in enumerate(stack):
        xml.append(f'<layer name="{name}" src="data/{i:02d}_{name}.png" x="0" y="0" '
                   f'opacity="{0.6 if name in LAYERS else 1.0}" visibility="{vis}" '
                   f'edit-locked="{locked}"/>')
    xml += ["</stack>", "</image>"]
    thumb = source.convert("RGB")
    thumb.thumbnail((256, 256))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "image/openraster")  # stored, first
        z.writestr("stack.xml", "\n".join(xml), compress_type=zipfile.ZIP_DEFLATED)
        for i, (name, im, _, _) in enumerate(stack):
            z.writestr(f"data/{i:02d}_{name}.png", _png(im))
        z.writestr("Thumbnails/thumbnail.png", _png(thumb))


def read_layers(path: Path):
    """{layer name: bool mask (PIL 'L', 255 = in)} for obj/new/old/extra, by layer NAME
    (programs may rename files inside the zip or reorder the stack)."""
    import re  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    out = {}
    with zipfile.ZipFile(path) as z:
        xml = z.read("stack.xml").decode()
        w, h = (int(v) for v in re.search(r'<image[^>]*\bw="(\d+)"[^>]*\bh="(\d+)"', xml).groups())
        for tag in re.findall(r"<layer\b[^>]*>", xml):
            name = re.search(r'\bname="([^"]*)"', tag).group(1).strip().lower()
            if name not in LAYERS:
                continue
            src = re.search(r'\bsrc="([^"]*)"', tag).group(1)
            x = int(float(re.search(r'\bx="([-\d.]+)"', tag).group(1))) if ' x="' in tag else 0
            y = int(float(re.search(r'\by="([-\d.]+)"', tag).group(1))) if ' y="' in tag else 0
            im = Image.open(io.BytesIO(z.read(src))).convert("RGBA")
            a = im.getchannel("A").point(lambda v: 255 if v >= 128 else 0)
            full = Image.new("L", (w, h), 0)
            full.paste(a, (x, y))          # Krita crops layers to their content
            out[name] = full
    return out


# ---------- sheets ----------
def sheets(cs, out_dir: Path):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for n, c in enumerate(cs, 1):
        im = Image.open(c["image"]).convert("RGB")
        x0, y0, x1, y1 = c["target"]
        bw, bh = x1 - x0, y1 - y0
        box = (max(0, int(x0 - .6 * bw)), max(0, int(y0 - .25 * bh)),
               min(im.width, int(x1 + .6 * bw)), min(im.height, int(y1 + .25 * bh)))
        cr = im.crop(box)
        ImageDraw.Draw(cr).rectangle((x0 - box[0], y0 - box[1], x1 - box[0], y1 - box[1]),
                                     outline=(0, 255, 0), width=max(2, cr.width // 150))
        cr.thumbnail((620, 560))
        tile = Image.new("RGB", (640, 720), "white")
        tile.paste(cr, (10, 130))
        d = ImageDraw.Draw(tile)
        d.text((10, 6), f"{n:02d}  {c['id']}   [{c['domain']}]", fill=(0, 0, 0))
        ins = c["instruction"]
        for k in range(0, min(len(ins), 300), 100):
            d.text((10, 28 + k // 100 * 18), ins[k:k + 100], fill=(0, 0, 0))
        note = c.get("note", "")
        for k in range(0, min(len(note), 200), 100):
            d.text((10, 86 + k // 100 * 18), ("note: " if k == 0 else "      ") +
                   note[k:k + 100], fill=(90, 90, 90))
        d.text((10, 698), "repose?  (does the named hand have to move to hold it)",
               fill=(160, 0, 0))
        tiles.append(tile)
    for s in range(0, len(tiles), 6):
        page = Image.new("RGB", (640 * 3, 720 * 2), "white")
        for i, t in enumerate(tiles[s:s + 6]):
            page.paste(t, ((i % 3) * 640, (i // 3) * 720))
        page.save(out_dir / f"sheet_{s // 6 + 1}.png")


def prepare():
    from PIL import Image  # noqa: PLC0415
    cs = hold_cases()
    assert len(cs) == 30, len(cs)
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = OUT / "cases.json"
    sha = hashlib.sha256(Path(CASES).read_bytes()).hexdigest()
    if frozen.exists():          # frozen: re-derive and refuse on any difference
        old = json.loads(frozen.read_text())
        if old["source_sha256"] != sha or [c["id"] for c in old["cases"]] != [c["id"] for c in cs]:
            raise SystemExit(f"{frozen} differs from a fresh derivation; not overwriting")
    else:
        frozen.write_text(json.dumps({"source": CASES, "source_sha256": sha,
                                  "rule": "attach & hold & Sa2VA cls target, minus airforce",
                                  "cases": [{"n": n, "id": c["id"], "image": c["image"],
                                             "target": c["target"], "domain": c["domain"],
                                             "instruction": c["instruction"]}
                                            for n, c in enumerate(cs, 1)]}, indent=1))
    if not (OUT / "sheets" / "sheet_1.png").exists():
        sheets(cs, OUT / "sheets")
    tags = OUT / "tags.json"
    if not tags.exists():
        tags.write_text(json.dumps({c["id"]: {"repose": None, "note": ""} for c in cs},
                                   indent=1))
    (OUT / "layers").mkdir(exist_ok=True)
    for n, c in enumerate(cs, 1):
        p = OUT / "layers" / f"{stem(n, c['id'])}.ora"
        if not p.exists():
            write_ora(p, Image.open(c["image"]), tuple(c["target"]))
    print(f"{len(cs)} cases -> {frozen}; sheets {OUT}/sheets; fill {tags}; "
          f"draw in {OUT}/layers/*.ora")


def check():
    from PIL import Image  # noqa: PLC0415
    cs = json.loads((OUT / "cases.json").read_text())["cases"]
    tags = json.loads((OUT / "tags.json").read_text())
    bad = 0
    for c in cs:
        t = tags.get(c["id"], {}).get("repose")
        p = OUT / "layers" / f"{stem(c['n'], c['id'])}.ora"
        if t is None:
            print(f"{c['n']:02d} {c['id']:<26} untagged")
            bad += 1
            continue
        L = read_layers(p)
        size = Image.open(c["image"]).size
        area = {k: L[k].histogram()[255] if k in L else 0 for k in LAYERS}
        miss = [k for k in REQUIRED[bool(t)] if area[k] == 0]
        extra = [k for k in ("old", "extra") if not t and area[k] > 0]
        wrong = [k for k in L if L[k].size != size]
        flag = ("MISSING " + ",".join(miss) if miss else "") + \
               (" UNEXPECTED " + ",".join(extra) if extra else "") + \
               (" SIZE " + ",".join(wrong) if wrong else "")
        bad += bool(miss or wrong)
        print(f"{c['n']:02d} {c['id']:<26} {'repose' if t else 'no_repose':<9} "
              + " ".join(f"{k}={area[k] / (size[0] * size[1]):.3f}" for k in LAYERS)
              + (f"   {flag}" if flag else ""))
    print("OK" if not bad else f"{bad} case(s) incomplete")


def self_test():
    import tempfile  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    src = Image.new("RGB", (64, 48), (200, 100, 50))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.ora"
        write_ora(p, src, (10, 10, 30, 40))
        with zipfile.ZipFile(p) as z:
            assert z.namelist()[0] == "mimetype" and z.read("mimetype") == b"image/openraster"
            assert z.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
        L = read_layers(p)
        assert set(L) == set(LAYERS) and all(m.getbbox() is None for m in L.values())
        # simulate an editor saving a cropped, painted 'obj' layer at an offset
        with zipfile.ZipFile(p) as z:
            files = {n: z.read(n) for n in z.namelist()}
        patch = Image.new("RGBA", (10, 5), (255, 0, 0, 255))
        ImageDraw.Draw(patch).point((0, 0), fill=(255, 0, 0, 40))   # faint pixel: not in
        files["data/00_obj.png"] = _png(patch)
        files["stack.xml"] = files["stack.xml"].replace(
            b'name="obj" src="data/00_obj.png" x="0" y="0"',
            b'name="obj" src="data/00_obj.png" x="20" y="7"')
        with zipfile.ZipFile(p, "w") as z:
            for n, b in files.items():
                z.writestr(n, b)
        m = read_layers(p)["obj"]
        assert m.size == (64, 48) and m.histogram()[255] == 49
        assert m.getpixel((21, 7)) == 255 and m.getpixel((20, 7)) == 0
        assert m.getpixel((19, 7)) == 0 and m.getpixel((29, 11)) == 255
    print("SELF-TEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.prepare:
        prepare()
    elif a.check:
        check()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
