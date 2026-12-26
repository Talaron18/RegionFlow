"""E1y-attn: inside the grey, does the model stop reading the source under the OLD ARM only? (CPU, saved records)

For every LoRA / base run and map condition: the mean attention of output cells on the 3x3 source cells beneath them
(`nb3_src`, cond pass, all steps), for grey cells on the visible old arm and for the other grey cells, and their ratio.
Near 1: the old arm is read like any other source. Near 0.2: it is skipped. A readout of what the output did, not a cause.
Old arm: renders = drafts.visible (part-ID image); E1 cases = runs/e1/layers_y *_old.png (hand-drawn, so rougher).

    python bench/e1y_attn_oldarm.py            # table -> stdout and runs/e1/attn/oldarm.json
    python bench/e1y_attn_oldarm.py --figure   # + runs/e1/attn/source_heat_by_condition.jpg (from the saved panels)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import e1y_attn as A  # noqa: E402
import e1y_attn_claims as C  # noqa: E402

ROOT = Path("runs/e1/attn")
MODELS = ("base", "e1b", "e1d", "e1r")


def old_mask(case, kind):
    """(old-arm mask, crop window) at image size."""
    if kind == "render":
        import drafts as D
        from e1_inpaint import crop_window
        d = D.E3 / "scenes" / case
        R = np.asarray(Image.open(d / "R_O.png").convert("L")) > 127
        return D.visible(d, json.loads((d / "scene.json").read_text())), crop_window([R], R.shape)
    import e1_inpaint as E
    c = {c["id"]: c for c in E.load_cases()}[case]
    m = np.asarray(Image.open(E.OUT / "layers_y" / f"{E.stem(c)}_old.png").convert("L")) > 127
    return m, json.loads((E.OUT / "regions_y.json").read_text())[case]["window"]


def split(d, cond, mask, win):
    acc, (gh, gw), in_r, _ = A.load_npz(d / f"{cond}.npz")
    x0, y0, x1, y1 = win
    m = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((gw, gh), Image.NEAREST)
    old = np.asarray(m).reshape(-1) > 127
    grey = in_r & (C.labels(Image.open(d / "map.png"), gh, gw) == "grey")
    nb = A._sum_bins(acc, "nb3_src")
    if not (grey & old).any():
        return None
    a, b = float(nb[grey & old].mean()), float(nb[grey & ~old].mean())
    return {"old_cells": int((grey & old).sum()), "old": round(a, 4), "other": round(b, 4), "ratio": round(a / b, 2)}


def figure():
    rows = []
    for i in ("003", "016", "017", "027"):
        ps = [Image.open(ROOT / f"{k}_render" / f"panel_e3_{i}.png").convert("RGB") for k in MODELS]
        rh = (ps[0].height - 62) // 3
        for r, c in ((1, "map only"), (2, "map + prompt")):
            ims = [p.crop((x, 22 + r * rh, x + 220, 18 + (r + 1) * rh)) for p in ps for x in (296, 974)]
            h = 210
            w = int(220 * h / ims[0].height)
            t = Image.new("RGB", (8 * (w + 3) + 85, h + 14), "white")
            dr = ImageDraw.Draw(t)
            dr.text((2, h // 2), f"e3_{i}\n{c}", fill=(0, 0, 0))
            for n, q in enumerate(ims):
                t.paste(q.resize((w, h)), (85 + n * (w + 3), 14))
                dr.text((87 + n * (w + 3), 1), f"{MODELS[n // 2]} output" if n % 2 == 0 else "reads source", fill=(0, 0, 0))
            rows.append(t)
    o = Image.new("RGB", (max(t.width for t in rows), sum(t.height for t in rows)), "white")
    y = 0
    for t in rows:
        o.paste(t, (0, y))
        y += t.height
    o.save(ROOT / "source_heat_by_condition.jpg", quality=88)


def main():
    out = {}
    for kind in ("render", "constr"):
        for k in MODELS:
            for d in sorted(p for p in (ROOT / f"{k}_{kind}").iterdir() if p.is_dir()):
                mask, win = old_mask(d.name, kind)
                for cond in ("map", "both"):
                    if (d / f"{cond}.npz").exists():
                        out[f"{k}_{kind}/{d.name}/{cond}"] = split(d, cond, mask, win)
    (ROOT / "oldarm.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:45s} {v}")
    if "--figure" in sys.argv:
        figure()


if __name__ == "__main__":
    main()
