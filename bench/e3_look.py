"""A look page over the E3 render scenes (runs/e3): each case's source, oracle map, outputs and the rendered
target side by side, cropped to the R window with R outlined, with the reviewed sitting verdicts under each
output. Descriptive only: every arm shown was judged and unblinded in its sitting before this page existed.

    python bench/e3_look.py                  # -> runs/e3/look.html
    python bench/e3_look.py --arms O OL PL OB OD OR   # any arm whose outputs exist in runs/e3/out
    python bench/e3_look.py --self-test
"""
import argparse
import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_editor import OUT, load_cases, out_path, sitting_dir  # noqa: E402

ARM_NOTE = {
    "O": "E1b-zero: klein-4B distilled, no LoRA, oracle map",
    "P": "E1b-zero, Sonnet map",
    "OL": "E1b LoRA (base-4B, 28 steps), oracle map",
    "PL": "E1b LoRA, Sonnet map",
    "OB": "base-4B, 28 steps, no LoRA, oracle map",
    "OD": "E1d gated map LoRA, oracle map",
    "OR": "E1r LoRA (render adapter dropped), oracle map",
    "klein": "klein, instruction only",
    "qwen": "qwen, instruction only",
}
DEFAULT_ARMS = ("O", "OL", "PL")


def verdicts():
    """(case id, arm) -> list of 'verdict/limb' from every scored sitting (reviewed ledgers), sitting-tagged."""
    out = {}
    for n in (1, 2, 3, 4, 5):
        d = sitting_dir(n)
        if not (d / "ledger.json").exists() or not (d / "key.json").exists():
            continue
        led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
        for k in json.loads((d / "key.json").read_text()):
            e = led.get(k["panel"])
            if e and e.get("verdict"):
                out.setdefault((k["id"], k["arm"]), []).append(f"s{n}: {e['verdict']}/{e.get('limb') or '-'}")
    return out


def window(R, pad=0.15):
    ys, xs = np.nonzero(R)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    py, px = int((y1 - y0) * pad) + 8, int((x1 - x0) * pad) + 8
    H, W = R.shape
    return max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)


def outline(img, R, colour=(0, 220, 0)):
    """img HxWx3 uint8; draws R's boundary (2 px) in colour."""
    e = R.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
        e &= np.roll(np.roll(R, dy, 0), dx, 1)
    o = img.copy()
    o[R & ~e] = colour
    return o


def tile_b64(a, tile):
    from PIL import Image  # noqa: PLC0415
    im = Image.fromarray(a)
    s = tile / max(im.size)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return base64.b64encode(b.getvalue()).decode()


def build(arms, out, tile=230, cases="cases.json"):
    from PIL import Image  # noqa: PLC0415
    V = verdicts()
    cs = load_cases(None, cases)
    have = [a for a in arms if any(out_path(c["id"], a).exists() for c in cs)]
    missing = [a for a in arms if a not in have]
    cols = ["source", "map (oracle)"] + have + ["target (truth)"]
    rows = []
    for c in cs:
        d = Path(c["_dir"])
        R = np.asarray(Image.open(d / "R_O.png").convert("L")) >= 128
        if not R.any():
            continue
        x0, y0, x1, y1 = window(R)
        ims = [("source", d / "source.png"), ("map (oracle)", d / "map_O.png")]
        ims += [(a, out_path(c["id"], a)) for a in have] + [("target (truth)", d / "target.png")]
        cells = []
        for name, p in ims:
            if not p.exists():
                cells.append("<td class=miss>—</td>")
                continue
            a = np.asarray(Image.open(p).convert("RGB"))
            if a.shape[:2] != R.shape:
                a = np.asarray(Image.fromarray(a).resize(R.shape[::-1], Image.BICUBIC))
            if name != "map (oracle)":
                a = outline(a, R)
            v = "<br>".join(html.escape(x) for x in V.get((c["id"], name), []))
            cells.append(f"<td><img src='data:image/jpeg;base64,{tile_b64(a[y0:y1, x0:x1], tile)}'>"
                         f"<div class=v>{v}</div></td>")
        instr = html.escape(c.get("instruction", ""))
        rows.append(f"<tr><th>{c['id']}<div class=i>{instr}</div></th>{''.join(cells)}</tr>")
    head = "".join(f"<th>{html.escape(n)}<div class=i>{html.escape(ARM_NOTE.get(n, ''))}</div></th>" for n in cols)
    note = f"<p>arms with no outputs yet: {', '.join(missing)}</p>" if missing else ""
    page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>E3 renders: outputs side by side</title>
<style>body{{font:13px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
table{{border-collapse:collapse}}td,th{{padding:4px;vertical-align:top;border-bottom:1px solid #ddd}}
th{{text-align:left;font-weight:600;max-width:230px}}.i{{font-weight:400;color:#666;font-size:11px}}
.v{{font-size:11px;color:#444}}.miss{{color:#aaa;text-align:center}}
thead th{{position:sticky;top:0;background:#fafafa;z-index:1}}</style></head><body>
<h2>E3 render scenes: outputs side by side</h2>
<p>Crops of the R window (+15%), R outlined in green (not on the map). Under each output: the reviewed verdict/limb
from every sitting it was judged in. All shown arms were scored and unblinded before this page.</p>{note}
<table><thead><tr><th>case</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></body></html>"""
    Path(out).write_text(page)
    print(f"{len(rows)} cases, columns {cols} -> {out}")


def self_test():
    R = np.zeros((40, 60), bool)
    R[10:20, 20:30] = True
    x0, y0, x1, y1 = window(R)
    assert x0 < 20 and y0 < 10 and x1 > 30 and y1 > 20 and x1 <= 60 and y1 <= 40
    o = outline(np.zeros((40, 60, 3), np.uint8), R)
    assert o[10, 25].tolist() == [0, 220, 0] and o[15, 25].tolist() == [0, 0, 0] and o[5, 5].sum() == 0
    assert set(DEFAULT_ARMS) <= set(ARM_NOTE)
    print("e3_look self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    ap.add_argument("--out", default=str(OUT / "look.html"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    self_test() if a.self_test else build(a.arms, a.out)
