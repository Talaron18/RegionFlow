"""E1z step 1: measured joints and limb widths for the 30 E1 cases (run on the user's machine).

Why: Claude places joints and limb widths by eye and gets them wrong (joints too high/low, limbs too
thick/thin; the user, 2026-12-16). E1z draws the whole figure from MEASURED joints instead.

- Joints: ViTPose (usyd-community/vitpose-plus-base, COCO-17 head), run on each case's person box
  (cases.json `target`). The weights come from huggingface's CDN, which the cloud container cannot reach.
- Widths: for each arm bone (shoulder-elbow, elbow-wrist) of both arms, 2 x the median distance-transform
  value of the person mask along the middle half of the bone. Mask: the Sa2VA person mask
  (runs/fresh/attach_masks) if present, else NONE (widths then come from body proportions at draw time,
  and the json says so). The mask is never guessed from a dilated region.
- Writes runs/e1/pose/keypoints.json and runs/e1/pose/overlay_NN_<id>.png (+ sheet_*.png) for Claude to
  check case by case before any keypoint is used (habit 1). Failed cases are flagged there, not guessed.

    python bench/e1z_pose.py               # GPU or CPU, ~1 min
    python bench/e1z_pose.py --self-test   # CPU, no model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODEL = "usyd-community/vitpose-plus-base"
COCO = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")
BONES = {"l_upper": (5, 7), "l_fore": (7, 9), "r_upper": (6, 8), "r_fore": (8, 10)}
SKELETON = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4))
OUT = Path("runs/e1/pose")


def bone_width(mask, p, q, lo=0.25, hi=0.75, n=24):
    """2 x median distance-to-background along the middle of segment p->q; nan if the samples leave the mask."""
    from scipy import ndimage  # noqa: PLC0415
    dt = ndimage.distance_transform_edt(mask)
    H, W = mask.shape
    vals = []
    for t in np.linspace(lo, hi, n):
        x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < W and 0 <= yi < H and mask[yi, xi]:
            vals.append(dt[yi, xi])
    return float(2 * np.median(vals)) if len(vals) >= n // 2 else float("nan")


def run(args):
    import torch  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    from transformers import AutoProcessor, VitPoseForPoseEstimation  # noqa: PLC0415
    import e1_inpaint as E  # noqa: PLC0415
    OUT.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(MODEL)
    model = VitPoseForPoseEstimation.from_pretrained(MODEL).eval()
    res, tiles = {}, []
    for c in E.load_cases():
        im = Image.open(c["image"]).convert("RGB")
        x0, y0, x1, y1 = c["target"]
        box = [[x0, y0, x1 - x0, y1 - y0]]
        inp = proc(im, boxes=[box], return_tensors="pt")
        with torch.no_grad():
            o = model(**inp, dataset_index=torch.tensor([0]))         # 0 = COCO head
        r = proc.post_process_pose_estimation(o, boxes=[box])[0][0]
        kp, sc = r["keypoints"].numpy().astype(float), r["scores"].numpy().astype(float)
        mp = E.SA2VA_MASKS / f"{c['id']}.png"
        widths, wsrc = {}, None
        if mp.exists():
            m = np.asarray(Image.open(mp).convert("L").resize(im.size, Image.NEAREST)) >= 128
            widths = {b: bone_width(m, kp[i], kp[j]) for b, (i, j) in BONES.items()}
            wsrc = str(mp)
        res[c["id"]] = {"keypoints": {n_: [float(kp[i][0]), float(kp[i][1]), float(sc[i])]
                                      for i, n_ in enumerate(COCO)},
                        "widths": widths, "width_source": wsrc, "box": c["target"]}
        d = ImageDraw.Draw(im)
        lw = max(3, im.size[0] // 300)
        for a, b in SKELETON:
            if sc[a] > .3 and sc[b] > .3:
                d.line([tuple(kp[a]), tuple(kp[b])], fill=(0, 255, 0), width=lw)
        for i, (x, y) in enumerate(kp):
            col = (255, 60, 60) if COCO[i].startswith("l_") else (60, 140, 255) if COCO[i].startswith("r_") \
                else (255, 255, 0)
            d.ellipse([x - 2 * lw, y - 2 * lw, x + 2 * lw, y + 2 * lw], fill=col if sc[i] > .3 else (128, 128, 128))
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 255), width=lw)
        m_ = (x1 - x0) // 3
        crop = im.crop((max(0, x0 - m_), max(0, y0 - m_), min(im.size[0], x1 + m_), min(im.size[1], y1 + m_)))
        crop.thumbnail((640, 640))
        crop.save(OUT / f"overlay_{c['n']:02d}_{c['id']}.png")
        tiles.append((c["id"], crop))
        print(f"  {c['id']}: arm joints score {sc[5:11].round(2).tolist()}; widths {widths or 'no mask'}")
    (OUT / "keypoints.json").write_text(json.dumps({"model": MODEL, "coco": COCO, "cases": res}, indent=1))
    for s in range(0, len(tiles), 6):
        sheet = Image.new("RGB", (3 * 650, 2 * 670), "white")
        dr = ImageDraw.Draw(sheet)
        for k, (cid, t) in enumerate(tiles[s:s + 6]):
            x, y = (k % 3) * 650, (k // 3) * 670
            dr.text((x + 4, y + 4), cid + "  (red = person's LEFT, blue = RIGHT, grey = score < .3)", fill="black")
            sheet.paste(t, (x, y + 22))
        sheet.save(OUT / f"sheet_{s // 6 + 1}.png")
    print(f"-> {OUT}/keypoints.json, overlays, sheet_*.png; push with: git add -f {OUT}")


def self_test():
    m = np.zeros((60, 100), bool)
    m[20:40, 10:90] = True                               # a horizontal bar 20 px thick
    w = bone_width(m, (15, 30), (85, 30))
    assert abs(w - 20) <= 2, w
    assert np.isnan(bone_width(m, (15, 5), (85, 5)))     # bone outside the mask
    assert len(COCO) == 17 and all(max(b) < 17 for b in SKELETON)
    print("e1z_pose self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    self_test() if a.self_test else run(a)


if __name__ == "__main__":
    main()
