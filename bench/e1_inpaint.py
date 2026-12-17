"""E1 — region + zero-shot inpaint (MODERN_BASE_EVAL.md, "E1 — region + zero-shot inpaint";
rules fixed there before any E1 image). Steps, in order:

    # 0. (done) cases, sheets, tags, layers: bench/e1_prep.py
    # 1. BrushEdit's add-path box from a VLM (GPU, ~16 GB)
    python bench/e1_inpaint.py --vlm [--vlm-repo Qwen/Qwen2.5-VL-7B-Instruct]
    # 2. the four regions per case + shared crop window + previews (CPU)
    python bench/e1_inpaint.py --regions          # look at runs/e1/previews/*.png
    # 3. settings smoke on images OUTSIDE the 30 (one mask PNG each, white = R)
    python bench/e1_inpaint.py --smoke --image <img> --mask <png> --prompt "<text>" \
        [--repo black-forest-labs/FLUX.2-klein-4B --steps 4 --guidance 1.0]
    #    fallback if R shows seams / mush / copied old content:
    #    --repo black-forest-labs/FLUX.2-klein-base-4B --steps 28 --guidance 4.0
    python bench/e1_inpaint.py --freeze-settings --repo <r> --steps <n> --guidance <g>
    # 4. prompts: runs/e1/prompts.json ({id: {"core": ..., "person": ...}}), frozen by Claude
    # 5. the 120 images (GPU)
    python bench/e1_inpaint.py --generate [--offload]
    # 6. blind panels, then fill runs/e1/blind/ledger.json (verdict, limb), then score
    python bench/e1_inpaint.py --panels
    python bench/e1_inpaint.py --score
    # E1g follow-up (only if its run condition in MODERN_BASE_EVAL.md holds): R greyed in
    # the reference image; recipe arm only; judged together with the E1 recipe outputs
    python bench/e1_inpaint.py --generate --followup greyref
    python bench/e1_inpaint.py --panels --followup greyref   # runs/e1/blind_greyref, 60 panels
    python bench/e1_inpaint.py --score --followup greyref
    # E1b-zero (map as image_reference, no training): same three commands, --followup map
    # E1b trained (MODERN_BASE_EVAL.md "E1b trained"): arm B = base-4B with the map, no LoRA;
    # arm C = base-4B + LoRA; then one 90-panel sitting with arm A = the E1b-zero outputs
    python bench/e1_inpaint.py --generate --followup map_base
    python bench/e1_inpaint.py --generate --followup map_lora --lora <lora dir>
    python bench/e1_inpaint.py --panels --followup e1b          # runs/e1/blind_e1b, 90 panels
    python bench/e1_inpaint.py --score --followup e1b
    # E1d (MODERN_BASE_EVAL "E1d"): arm D = gated map LoRA (bench/e1b_train.py --train --map-lora)
    python bench/e1_inpaint.py --generate --followup map_gated --lora <E1d LoRA dir>
    python bench/e1_inpaint.py --panels --followup e1d          # runs/e1/blind_e1d, 90 panels (A, C, D)
    python bench/e1_inpaint.py --score --followup e1d
    # E1r (render-look adapter): arm E = C trained with the adapter frozen, adapter dropped at test
    python bench/e1_inpaint.py --generate --followup map_lora_r --lora <E1r edit LoRA dir>
    python bench/e1_inpaint.py --panels --followup e1r          # runs/e1/blind_e1r, 90 panels (A, C, E)
    python bench/e1_inpaint.py --score --followup e1r
    # E1w (MODERN_BASE_EVAL.md "E1w"): generate wide (target's inst region | recipe R, same
    # map as E1b-zero), keep narrow (recipe R); then a 60-panel sitting with arm A re-judged
    python bench/e1_inpaint.py --generate --followup wide
    python bench/e1_inpaint.py --panels --followup wide         # runs/e1/blind_wide, 60 panels
    python bench/e1_inpaint.py --score --followup wide
    # E1m (map encoding, MODERN_BASE_EVAL.md "E1m"): everything frozen to E1b-zero except the
    # map; arm O = outline map (3-px blue / red outlines inside R, no grey), arm G = grey
    # reference + the E1b-zero filled map; then one 90-panel sitting with arm A = E1b-zero
    python bench/e1_inpaint.py --generate --followup outline    # runs/e1/out_outline
    python bench/e1_inpaint.py --generate --followup greymap     # runs/e1/out_greymap
    python bench/e1_inpaint.py --panels --followup e1m          # runs/e1/blind_e1m, 90 panels
    python bench/e1_inpaint.py --score --followup e1m

Arms (one per region; inpainter, prompt core, seed and crop window shared):
  recipe  dilate(old | new | obj | extra, d)                 the §3.4 recipe
  inst    dilate(Sa2VA instance mask | obj, d)               + person prompt
  bbox    dilate(target box | box(obj), d)                   + person prompt
  vlm     dilate(VLM box, d), BrushEdit's add path           (core prompt)
d = round(1.5% of the image diagonal). Outside R every output pixel equals the source:
checked per image, and a non-zero difference stops the run.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("runs/e1")
SA2VA_MASKS = Path("runs/fresh/attach_masks")
ARMS = ("recipe", "inst", "bbox", "vlm")
PERSON_ARMS = ("inst", "bbox")
D_FRAC = 0.015
CROP_MARGIN = 0.10
FEATHER = 4.0
SEED = 0
MODEL_AREA = 1024 * 1024           # as arm T's klein edits (fresh_cases.edit)
SHUFFLE_SEED = 20261201
STRENGTH = 1.0

# baseline on the same 30 (klein crop-box, user-judged, arm T) — MODERN_BASE_EVAL.md
BASE_EDIT_RIGHT, BASE_WITHIN_R = 18, 7
PASS_EDIT_RIGHT, PASS_WITHIN_R, E1B_WITHIN_R = 24, 7, 15

VERDICTS = ("no_object", "wrong_owner", "anatomy", "residue", "identity", "off_target",
            "degraded", "clean")
LIMBS = ("unchanged", "moved", "added", "shared", "removed", "other")
EDIT_OK = ("clean", "off_target", "degraded")
WITHIN_R_VERDICTS = ("no_object", "anatomy", "residue")
WITHIN_R_LIMBS = ("added", "shared")

# BrushEdit, app/qwen2/instructions.py, create_add_object_messages_qwen2 — the text its
# code builds, verbatim (incl. its spacing and "coordinnate"); {h}/{w} as it passes them.
BRUSHEDIT_ADD_TEXT = (
    "I need to add an object to the image following the instruction: {instr}. The image "
    "size is height {h}px and width {w}px. The top - left corner is coordinate [0 , 0]. "
    "The bottom - right corner is coordinnate [{h} , {w}].  \n                     Can you "
    "give me a possible bounding box of the location for the added object? Please output "
    "with the format of [top - left x coordinate , top - left y coordinate , box width , "
    "box height]. You should only output the bounding box position and nothing else. "
    "Please refer to the example below for the desired format.\n                    "
    "[Examples]\n                     [19, 101, 32, 153]\n                      "
    "[54, 12, 242, 96]")
BRUSHEDIT_BOX_RE = r"\[\d{1,3}(?:,\s*\d{1,3}){3}\]"     # app/src/vlm_pipeline.py


# ------------------------------------------------------------ geometry -----
def disk_dilate(m: np.ndarray, d: int) -> np.ndarray:
    """Binary dilation by a Euclidean disk of radius d (row spans + 1-D running max)."""
    m = np.asarray(m, bool)
    if d <= 0 or not m.any():
        return m.copy()
    H, W = m.shape
    out = np.zeros_like(m)
    c = np.concatenate([np.zeros((H, 1), np.int32), np.cumsum(m, 1, dtype=np.int32)], 1)
    for dy in range(-d, d + 1):
        w = int(math.floor(math.sqrt(d * d - dy * dy)))
        lo = np.clip(np.arange(W) - w, 0, W)
        hi = np.clip(np.arange(W) + w + 1, 0, W)
        row = (c[:, hi] - c[:, lo]) > 0          # horizontal dilation by w
        if dy >= 0:
            out[dy:] |= row[:H - dy]
        else:
            out[:dy] |= row[-dy:]
    return out


def box_mask(box, shape) -> np.ndarray:
    H, W = shape
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
    return m


def bbox_of(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def dilation_radius(w: int, h: int) -> int:
    return int(round(D_FRAC * math.hypot(w, h)))


def regions_for(layers: dict, inst: np.ndarray | None, target, vlm_box, shape) -> dict:
    """The four R masks (bool, full size). layers: name -> bool mask; vlm_box xyxy or None."""
    H, W = shape
    d = dilation_radius(W, H)
    z = np.zeros((H, W), bool)
    get = lambda k: layers.get(k, z)                          # noqa: E731
    obj = get("obj")
    R = {"recipe": disk_dilate(get("old") | get("new") | obj | get("extra"), d)}
    R["inst"] = disk_dilate(inst | obj, d) if inst is not None else None
    R["bbox"] = disk_dilate(box_mask(target, shape) | box_mask(bbox_of(obj), shape), d) \
        if obj.any() else None
    R["vlm"] = disk_dilate(box_mask(vlm_box, shape), d) if vlm_box is not None else None
    return R


def crop_window(masks, shape, margin=CROP_MARGIN):
    """bbox of the union of all masks, + margin of its size per side, clamped."""
    H, W = shape
    u = np.zeros((H, W), bool)
    for m in masks:
        if m is not None:
            u |= m
    x0, y0, x1, y1 = bbox_of(u)
    mx, my = int(round(margin * (x1 - x0))), int(round(margin * (y1 - y0)))
    return (max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my))


def blend_alpha(R: np.ndarray, feather=FEATHER) -> np.ndarray:
    """Gaussian(R) x R in [0, 1]: soft inside R near its border, exactly 0 outside R."""
    from PIL import Image, ImageFilter  # noqa: PLC0415
    a = np.asarray(Image.fromarray(R.astype(np.uint8) * 255).filter(
        ImageFilter.GaussianBlur(feather)), np.float32) / 255.0
    return a * R


def composite_exact(src: np.ndarray, gen: np.ndarray, R: np.ndarray) -> np.ndarray:
    a = blend_alpha(R)[..., None]
    out = np.rint(src.astype(np.float32) * (1 - a) + gen.astype(np.float32) * a)
    out = out.clip(0, 255).astype(np.uint8)
    out[~R] = src[~R]
    diff = int(np.abs(out[~R].astype(int) - src[~R].astype(int)).max()) if (~R).any() else 0
    if diff != 0:
        raise SystemExit(f"outside-R check failed: max diff {diff}")
    return out


# ------------------------------------------------------------ VLM box ------
def brushedit_resize(w: int, h: int):
    """BrushEdit app (resize_default): short side -> 640, int(), aspect kept."""
    s = 640 / min(w, h)
    return int(w * s), int(h * s)


def parse_vlm_box(text: str, small_wh, full_wh):
    """BrushEdit's regex on the answer; [x, y, w, h] in the 640-short-side image ->
    xyxy in the source. None if nothing parses (BrushEdit then asks the user)."""
    found = re.findall(BRUSHEDIT_BOX_RE, text)
    if not found:
        return None
    x, y, bw, bh = (int(v) for v in found[0][1:-1].split(","))
    sx, sy = full_wh[0] / small_wh[0], full_wh[1] / small_wh[1]
    return (x * sx, y * sy, (x + bw) * sx, (y + bh) * sy)


def run_vlm(args):
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415
    from transformers import Qwen2_5_VLForConditionalGeneration as VLM  # noqa: PLC0415
    cases = load_cases()
    out = OUT / "vlm_boxes.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    model = VLM.from_pretrained(args.vlm_repo, torch_dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(args.vlm_repo)
    with out.open("a") as fh:
        for c in cases:
            if c["id"] in done:
                continue
            src = Image.open(c["image"]).convert("RGB")
            sw, sh = brushedit_resize(*src.size)
            small = src.resize((sw, sh), Image.NEAREST)      # BrushEdit's resize()
            text = BRUSHEDIT_ADD_TEXT.format(instr=c["instruction"], h=sh, w=sw)
            msgs = [{"role": "user", "content": [{"type": "text", "text": text},
                                                 {"type": "image", "image": small}]}]
            chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[chat], images=[small], padding=True, return_tensors="pt").to("cuda")
            ids = model.generate(**inp, max_new_tokens=128, do_sample=False)
            ans = proc.decode(ids[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
            box = parse_vlm_box(ans, (sw, sh), src.size)
            fh.write(json.dumps({"id": c["id"], "vlm_repo": args.vlm_repo, "small_wh": [sw, sh],
                                 "answer": ans, "box_xyxy": box}) + "\n")
            fh.flush()
            print(f"  {c['id']}: {ans.strip()[:60]!r} -> {box}")


# ------------------------------------------------------------ inputs -------
def load_cases():
    return json.loads((OUT / "cases.json").read_text())["cases"]


def stem(c):
    return f"{c['n']:02d}_{c['id']}"


def load_inputs(c):
    """source (np uint8), layers (bool), Sa2VA instance (bool or None), full case dict."""
    from PIL import Image  # noqa: PLC0415
    from e1_prep import read_layers  # noqa: PLC0415
    src = Image.open(c["image"]).convert("RGB")
    W, H = src.size
    L = {k: np.asarray(v) > 0 for k, v in read_layers(OUT / "layers" / f"{stem(c)}.ora").items()}
    mp = SA2VA_MASKS / f"{c['id']}.png"
    inst = (np.asarray(Image.open(mp).convert("L").resize((W, H), Image.NEAREST)) >= 128) \
        if mp.exists() else None
    full = next(x for x in json.loads(Path("bench/attach_cases.json").read_text())
                if x["id"] == c["id"])
    return np.asarray(src), L, inst, full


def vlm_boxes():
    p = OUT / "vlm_boxes.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def overlay(src, m, col, a=0.5):
    out = src.astype(np.float32).copy()
    out[m] = (1 - a) * out[m] + a * np.array(col, np.float32)
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    out[edge] = 0
    return out.astype(np.uint8)


def make_regions(args):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    tags = json.loads((OUT / "tags.json").read_text())
    boxes = vlm_boxes()
    (OUT / "regions").mkdir(parents=True, exist_ok=True)
    (OUT / "previews").mkdir(parents=True, exist_ok=True)
    table, missing = {}, []
    for c in load_cases():
        rep = tags.get(c["id"], {}).get("repose")
        if rep is None:
            missing.append(f"{c['id']}: untagged")
            continue
        src, L, inst, full = load_inputs(c)
        H, W = src.shape[:2]
        need = ("obj", "new") + (("old", "extra") if rep else ())
        empty = [k for k in need if not L.get(k, np.zeros(1, bool)).any()]
        if empty:
            missing.append(f"{c['id']}: empty layer(s) {empty}")
            continue
        vb = boxes.get(c["id"], {}).get("box_xyxy")
        R = regions_for(L, inst, full["target"], vb, (H, W))
        if R["inst"] is None:
            missing.append(f"{c['id']}: no Sa2VA mask at {SA2VA_MASKS}/{c['id']}.png")
        if c["id"] not in boxes:
            missing.append(f"{c['id']}: no VLM answer yet (run --vlm)")
        elif vb is None:
            print(f"  {c['id']}: VLM answer unparseable -> vlm arm is a fail for this case")
        win = crop_window([R[a] for a in ARMS], (H, W))
        sib = np.zeros((H, W), bool)
        for b in full.get("siblings", []):
            sib |= box_mask(b, (H, W))
        old_only = L.get("old", np.zeros((H, W), bool)) & ~(L["new"] | L["obj"])
        st = {"repose": bool(rep), "d": dilation_radius(W, H), "window": list(win),
              "disoccluded_frac": float(old_only.sum() / R["recipe"].sum()), "arms": {}}
        for a in ARMS:
            if R[a] is None:
                st["arms"][a] = None
                continue
            Image.fromarray(R[a].astype(np.uint8) * 255).save(OUT / "regions" / f"{stem(c)}_{a}.png")
            st["arms"][a] = {"area_frac": float(R[a].mean()),
                             "in_siblings_frac": float((R[a] & sib).sum() / R[a].sum())}
        table[c["id"]] = st
        # preview: layers | recipe | inst | bbox | vlm, cropped to the window
        x0, y0, x1, y1 = win
        lay = src.copy()
        for k, col in (("old", (255, 220, 0)), ("extra", (255, 0, 255)), ("new", (0, 80, 255)),
                       ("obj", (255, 0, 0))):
            if k in L:
                lay = overlay(lay, L[k], col, 0.55)
        tiles = [("layers", lay)] + [(a, overlay(src, R[a], (0, 255, 120)) if R[a] is not None
                                      else src) for a in ARMS]
        tw = 360
        th = int(tw * (y1 - y0) / max(1, x1 - x0))
        sheet = Image.new("RGB", (tw * len(tiles), th + 24), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (name, t) in enumerate(tiles):
            sheet.paste(Image.fromarray(t[y0:y1, x0:x1]).resize((tw, th)), (i * tw, 24))
            dr.text((i * tw + 6, 6), name + ("" if name == "layers" or R[name] is None else
                    f"  {st['arms'][name]['area_frac']:.3f}"), fill=(0, 0, 0))
        sheet.save(OUT / "previews" / f"{stem(c)}.png")
        print(f"  {stem(c)}: {'repose' if rep else 'no_repose'}  d={st['d']}  "
              f"disocc={st['disoccluded_frac']:.2f}  " + "  ".join(
                  f"{a}={st['arms'][a]['area_frac']:.3f}/sib{st['arms'][a]['in_siblings_frac']:.2f}"
                  for a in ARMS if st["arms"][a]))
    (OUT / "regions.json").write_text(json.dumps(table, indent=1))
    print(f"{len(table)} cases -> {OUT}/regions, previews in {OUT}/previews")
    if missing:
        print("NOT READY FOR --generate:\n  " + "\n  ".join(missing))


# ------------------------------------------------------------ generation ---
def load_pipe(repo, offload=False):
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinInpaintPipeline  # noqa: PLC0415
    pipe = Flux2KleinInpaintPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print(f"{repo}: is_distilled = {getattr(pipe.config, 'is_distilled', 'n/a')}")
    return pipe


def grey_inside(src: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Source with R filled mid-grey: what the inpainter gets as `image` in the E1g
    follow-up, so its reference tokens no longer show the old arm / empty hand inside R."""
    out = src.copy()
    out[R] = 128
    return out


MAP_GREY, MAP_OBJ, MAP_ARM = (128, 128, 128), (220, 30, 30), (40, 80, 230)
MAP_SUFFIX = (" The second image is a layout map: the blue shape is where the person's arm and "
              "hand go, the red shape is where the object goes, held in that hand. Follow the "
              "layout, but draw everything in the style of the first image; do not copy the "
              "flat colours of the map.")


def layout_map(src: np.ndarray, R: np.ndarray, layers: dict) -> np.ndarray:
    """E1b-zero map: source outside R; inside R grey, the object footprint red, the new
    arm / hand blue on top (the hand grips the object, so it is drawn last)."""
    out = src.copy()
    out[R] = MAP_GREY
    z = np.zeros(R.shape, bool)
    out[layers.get("obj", z) & R] = MAP_OBJ
    out[layers.get("new", z) & R] = MAP_ARM
    return out


OUTLINE_SUFFIX = (" The second image is a layout guide: the blue outline marks where the person's "
                  "arm and hand go, the red outline marks where the object goes, held in that "
                  "hand. The outlines are guides only: do not draw them.")


def outline_map(src: np.ndarray, R: np.ndarray, layers: dict, width: int = 3) -> np.ndarray:
    """E1m arm O map: the source; inside R only, `width`-px outlines (not fills) of the object
    (red) and new arm / hand (blue, drawn last) layers. Outline = layer & R minus its erosion."""
    out = src.copy()
    z = np.zeros(R.shape, bool)
    for name, col in (("obj", MAP_OBJ), ("new", MAP_ARM)):
        m = layers.get(name, z) & R
        edge = m & disk_dilate(~m, width)        # erosion by a disk of radius `width`: m minus it
        out[edge] = col
    return out


def inpaint(pipe, src: np.ndarray, R: np.ndarray, win, prompt, steps, guidance, seed=SEED,
            grey_ref=False, ref_map=None, keep=None):
    """Crop the shared window, inpaint R inside it, paste back; outside R == source.
    The pipeline encodes `image` UNMASKED as reference tokens (diffusers 0.43.0,
    Flux2KleinInpaintPipeline: ref_images = [image_latents_encoded]); grey_ref greys R
    in that image. Outside R nothing changes: latents there are blended from the same
    image, and composite_exact pastes the true source back.
    keep (E1w): the model inpaints R, but only `keep` (a subset of R) is pasted back;
    the output equals the source outside `keep`."""
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from flux2_klein_model import model_size  # noqa: PLC0415
    x0, y0, x1, y1 = win
    feed = grey_inside(src, R) if grey_ref else src
    crop = Image.fromarray(feed[y0:y1, x0:x1])
    mcrop = Image.fromarray(R[y0:y1, x0:x1].astype(np.uint8) * 255)
    w, h = model_size(*crop.size, area=MODEL_AREA)
    g = torch.Generator("cpu").manual_seed(seed)
    extra = {}
    if ref_map is not None:
        extra["image_reference"] = Image.fromarray(ref_map[y0:y1, x0:x1]).resize((w, h), Image.NEAREST)
    out = pipe(prompt=prompt, image=crop.resize((w, h), Image.BICUBIC), **extra,
               mask_image=mcrop.resize((w, h), Image.NEAREST), height=h, width=w,
               strength=STRENGTH, num_inference_steps=steps, guidance_scale=guidance,
               padding_mask_crop=None, generator=g).images[0]
    gen = src.copy()
    gen[y0:y1, x0:x1] = np.asarray(out.convert("RGB").resize(crop.size, Image.BICUBIC))
    # composite against the TRUE source (feed differs from src only inside R)
    if keep is not None:
        if (keep & ~R).any():
            raise ValueError("keep mask must lie inside the generate mask")
        return composite_exact(src, gen, keep)
    return composite_exact(src, gen, R)


def smoke(args):
    from PIL import Image  # noqa: PLC0415
    src = np.asarray(Image.open(args.image).convert("RGB"))
    R = np.asarray(Image.open(args.mask).convert("L").resize(src.shape[1::-1], Image.NEAREST)) >= 128
    pipe = load_pipe(args.repo, args.offload)
    win = crop_window([R], R.shape)
    out = inpaint(pipe, src, R, win, args.prompt, args.steps, args.guidance)
    d = OUT / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    name = f"{Path(args.image).stem}_{args.repo.split('/')[-1]}_s{args.steps}_g{args.guidance}.png"
    Image.fromarray(out).save(d / name)
    Image.fromarray(overlay(src, R, (0, 255, 120))).save(d / f"{Path(args.image).stem}_R.png")
    print(f"-> {d / name}")


def freeze_settings(args):
    p = OUT / "settings.json"
    if p.exists():
        raise SystemExit(f"{p} exists: settings are frozen")
    p.write_text(json.dumps({"repo": args.repo, "steps": args.steps, "guidance": args.guidance,
                             "strength": STRENGTH, "seed": SEED, "feather": FEATHER,
                             "frozen": datetime.date.today().isoformat()}, indent=1))
    print(f"-> {p}")


def prompt_for(prompts, cid, arm):
    p = prompts[cid]
    return p["core"] + (" " + p["person"] if arm in PERSON_ARMS else "")


def generate(args):
    from PIL import Image  # noqa: PLC0415
    s = json.loads((OUT / "settings.json").read_text())
    regions = json.loads((OUT / "regions.json").read_text())
    prompts = json.loads((OUT / "prompts.json").read_text())
    cases = load_cases()
    bad = [c["id"] for c in cases if c["id"] not in regions
           or any(regions[c["id"]]["arms"].get(a) is None and a != "vlm" for a in ARMS)
           or not prompts.get(c["id"], {}).get("core") or not prompts[c["id"]].get("person")]
    bad += [f"{c['id']} (no VLM answer)" for c in cases if c["id"] not in vlm_boxes()]
    if bad:
        raise SystemExit(f"not ready (regions / prompts / VLM): {bad}")
    fu = getattr(args, "followup", None)
    if fu == "wide":
        return generate_wide(args, s, regions, prompts, cases)
    if fu in ("outline", "greymap"):
        return generate_e1m(args, s, regions, prompts, cases, fu)
    if fu in E1Y_FOLLOWUPS:
        return generate_e1y(args, s, prompts, cases, fu)
    if fu in E1K_FOLLOWUPS:
        return generate_e1k(args, s, prompts, cases, fu)
    if fu in ("map_base", "map_lora", "map_gated", "map_lora_r"):   # E1b B / C, E1d D, E1r E: base settings
        s = dict(s, repo=args.repo_base, steps=E1B_STEPS, guidance=E1B_GUIDANCE,
                 lora=args.lora if fu in ("map_lora", "map_gated", "map_lora_r") else None)
        if fu in ("map_lora", "map_gated", "map_lora_r") and not args.lora:
            raise SystemExit(f"--followup {fu} needs --lora <dir>")
    from map_lora import is_gated, load_gated  # noqa: PLC0415
    if fu == "map_gated" and not is_gated(s.get("lora")):
        raise SystemExit("--followup map_gated (E1d arm D) needs a gated map LoRA dir (bench/map_lora.py MARKER)")
    if fu != "map_gated" and is_gated(s.get("lora")):
        raise SystemExit(f"{s['lora']} is a gated map LoRA: only --followup map_gated may load it")
    import render_adapter as ra  # noqa: PLC0415
    ra.refuse_adapter(s.get("lora"), f"--followup {fu}")
    if fu == "map_lora_r" and not ra.is_e1r(s.get("lora")):
        raise SystemExit(f"--followup map_lora_r (E1r arm E) needs an E1r edit LoRA dir ({ra.E1R_MARKER})")
    if fu != "map_lora_r" and ra.is_e1r(s.get("lora")):
        raise SystemExit(f"{s['lora']} is an E1r edit LoRA: only --followup map_lora_r may load it")
    if fu == "map_lora_r":                       # E1r: the edit LoRA alone; the adapter it trained with is logged
        s = dict(s, e1r=json.loads((Path(s["lora"]) / ra.E1R_MARKER).read_text()),
                 lora_sha=ra.weights_sha(s["lora"]))
    pipe = load_pipe(s["repo"], args.offload)
    if fu == "map_gated":                         # E1d: gate + mapiso mask; logged with every image
        s = dict(s, **load_gated(pipe, s["lora"]))
    elif s.get("lora"):
        pipe.load_lora_weights(s["lora"])
        print(f"LoRA loaded from {s['lora']}")
    g = fu == "greyref"
    arms = ("recipe",) if fu else ARMS
    out = OUT / (f"out_{fu}" if fu else "out")
    out.mkdir(parents=True, exist_ok=True)
    log = (OUT / (f"generate_{fu}.jsonl" if fu else "generate.jsonl")).open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    for c in cases:
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        if not (out / f"{stem(c)}_source.png").exists():
            Image.fromarray(src).save(out / f"{stem(c)}_source.png")
        win = tuple(regions[c["id"]]["window"])
        for a in arms:
            p = out / f"{stem(c)}_{a}.png"
            if p.exists():
                continue
            if regions[c["id"]]["arms"].get(a) is None:   # unparseable VLM box
                print(f"  {stem(c)} {a}: no region (counted as a fail)")
                continue
            R = np.asarray(Image.open(OUT / "regions" / f"{stem(c)}_{a}.png")) >= 128
            prompt, ref_map = prompt_for(prompts, c["id"], a), None
            if fu in ("map", "map_base", "map_lora", "map_gated", "map_lora_r"):
                ref_map = layout_map(src, R, load_inputs(c)[1])
                prompt += MAP_SUFFIX
                Image.fromarray(ref_map).save(out / f"{stem(c)}_map.png")
            img = inpaint(pipe, src, R, win, prompt, s["steps"], s["guidance"], grey_ref=g,
                          ref_map=ref_map)
            Image.fromarray(img).save(p)
            log.write(json.dumps({"id": c["id"], "arm": a, "followup": fu, "settings": s, "window": win,
                                  "script_sha": me}) + "\n")
            log.flush()
            print(f"  {stem(c)} {a}: done")


E1Y_FOLLOWUPS = ("e1y_stick", "e1y_constr")
E1Y_ARMS = (("C0", "out_map_lora"), ("Cs", "out_e1y_stick"), ("Cy", "out_e1y_constr"))


def e1y_inputs(c, fu, src):
    """(R_y, window, layers) for E1y arm Cs (the user's stick new/obj) or Cy (Claude's construction new/obj).
    Both share R_y and its window (bench/e1y_maps.py --build); outside R_y the output equals the source."""
    from e1y_maps import construction_layers, region_y  # noqa: PLC0415
    reg = json.loads((OUT / "regions_y.json").read_text())[c["id"]]
    R = region_y(c)
    win = tuple(reg["window"])
    x0, y0, x1, y1 = win
    if (R & ~box_mask(win, R.shape)).any():
        raise SystemExit(f"{c['id']}: R_y reaches outside its window {win}")
    if fu == "e1y_stick":
        L = load_inputs(c)[1]
        z = np.zeros(R.shape, bool)
        lay = {"obj": L.get("obj", z), "new": L.get("new", z)}
    else:
        lay = construction_layers(c)
    return R, win, lay


def generate_e1y(args, s, prompts, cases, fu):
    """E1y arms Cs / Cy: base-4B + the E1b LoRA (a plain map LoRA, not gated, not E1r), E1b's settings, the
    shared R_y, MAP_SUFFIX unchanged (MODERN_BASE_EVAL "E1y")."""
    from PIL import Image  # noqa: PLC0415
    import render_adapter as ra  # noqa: PLC0415
    from map_lora import is_gated  # noqa: PLC0415
    if not args.lora:
        raise SystemExit(f"--followup {fu} needs --lora <E1b LoRA dir>")
    if is_gated(args.lora) or ra.is_e1r(args.lora):
        raise SystemExit(f"{args.lora} is a gated or E1r LoRA: E1y uses the E1b map LoRA (arm C)")
    ra.refuse_adapter(args.lora, f"--followup {fu}")
    s = dict(s, repo=args.repo_base, steps=E1B_STEPS, guidance=E1B_GUIDANCE, lora=args.lora)
    pipe = load_pipe(s["repo"], args.offload)
    pipe.load_lora_weights(s["lora"])
    out = OUT / f"out_{fu}"
    out.mkdir(parents=True, exist_ok=True)
    log = (OUT / f"generate_{fu}.jsonl").open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    for c in cases:
        p = out / f"{stem(c)}_recipe.png"
        if p.exists():
            continue
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        R, win, lay = e1y_inputs(c, fu, src)
        ref_map = layout_map(src, R, lay)
        Image.fromarray(ref_map).save(out / f"{stem(c)}_map.png")
        img = inpaint(pipe, src, R, win, prompt_for(prompts, c["id"], "recipe") + MAP_SUFFIX, s["steps"],
                      s["guidance"], ref_map=ref_map)
        Image.fromarray(img).save(p)
        log.write(json.dumps({"id": c["id"], "arm": "recipe", "followup": fu, "settings": s, "window": win,
                              "script_sha": me}) + "\n")
        log.flush()
        print(f"  {stem(c)} {fu}: done")


def panels_e1y(args):
    """E1y sitting: C0 (E1b LoRA, stick map, original R; re-judged), Cs (stick map, R_y), Cy (construction map,
    R_y): 90 panels."""
    panels_three(E1Y_ARMS, SHUFFLE_SEED + 8, "blind_e1y",
                 extra=f"`degraded` includes {E1R_DEGRADED} (the E1d review's standard); ")


def repanel_e1y(args):
    """Rebuild the 3 blind_e1y panels of ONE case (--case) in place, from the current outputs, without
    reshuffling or touching the ledger (E1y alps6: its Cs/Cy outputs predated the R fix). Refuses unless the
    last Cs and Cy log rows for that case carry the case's current R_y window. Prints panel ids only."""
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    c = {c["id"]: c for c in load_cases()}.get(args.case)
    if c is None:
        raise SystemExit(f"--case: unknown id {args.case!r}")
    src = np.asarray(Image.open(c["image"]).convert("RGB"))
    for fu in ("e1y_stick", "e1y_constr"):
        _, win, _ = e1y_inputs(c, fu, src)
        rows = [json.loads(ln) for ln in (OUT / f"generate_{fu}.jsonl").read_text().splitlines() if ln.strip()]
        rows = [r for r in rows if r["id"] == c["id"]]
        if not rows or tuple(rows[-1]["window"]) != tuple(win):
            raise SystemExit(f"{c['id']} {fu}: last generate log row window "
                             f"{rows[-1]['window'] if rows else None} != current R_y window {list(win)}; "
                             f"delete out_{fu}/{stem(c)}_* and regenerate first")
    d = OUT / "blind_e1y"
    key = json.loads((d / "key.json").read_text())
    subs = dict(E1Y_ARMS)
    done = []
    for k in key:
        if k["id"] == c["id"]:
            panel(Image.open(c["image"]), Image.open(OUT / subs[k["arm"]] / f"{stem(c)}_recipe.png"),
                  c["target"], c["instruction"]).save(d / f"{k['panel']}.png")
            done.append(k["panel"])
    print(f"rebuilt {sorted(done)} (ledger untouched; rate these blind)")


def e1y_reading(er_y, wr_y, wr_s, b_clean, c_clean, colour_y, colour_s):
    """E1y rule (MODERN_BASE_EVAL "E1y", fixed before any map was drawn). Paired counts are Cy vs Cs on clean."""
    beats = lambda b, c: b - c >= 4 and sign_p(b, c) <= 0.05      # noqa: E731
    if er_y >= PASS_EDIT_RIGHT and wr_y <= PASS_WITHIN_R:
        return "PASS: Cy meets E1b's bar -> construction-level maps become the drafting standard; the image side reopens"
    if colour_y > colour_s:
        return f"KILL (paint guard): Cy shows map colour in {colour_y}/30, more than Cs's {colour_s}"
    if beats(b_clean, c_clean) and wr_y <= wr_s + E1D_WITHIN_MARGIN:
        return "SUPPORTED: better-shaped maps help C at zero shot; adopt the standard, then step 3 (draft-reading training)"
    return "KILL: map shape alone does not fix C at zero shot -> step 3 (draft-reading training), then route 3"


def score_e1y(args):
    """Cy vs Cs is primary; C0 is reported (old/region fix: Cs vs C0 on within-R / anatomy)."""
    d = OUT / "blind_e1y"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    if any(led[k["panel"]]["verdict"] not in VERDICTS or led[k["panel"]]["limb"] not in LIMBS for k in key):
        raise SystemExit("some panels lack a valid verdict / limb")
    res = {a: {} for a, _ in E1Y_ARMS}
    for k in key:
        e = led[k["panel"]]
        o = g_outcome(e["verdict"], e["limb"])
        res[k["arm"]][k["id"]] = dict(o, verdict=e["verdict"], clean=e1d_clean(e["verdict"], e["limb"]),
                                      copied="map colour" in e.get("notes", "").lower())
    ids = [c["id"] for c in load_cases()]
    tot = {a: {f: sum(res[a][i][f] for i in ids) for f in ("ok", "within_r_fail", "clean", "copied")}
           for a, _ in E1Y_ARMS}
    for a, _ in E1Y_ARMS:
        t = tot[a]
        print(f"arm {a}: edit-right {t['ok']}/30, within-R fail {t['within_r_fail']}/30, clean {t['clean']}/30, "
              f"map colour {t['copied']}/30, {dict(Counter(res[a][i]['verdict'] for i in ids))}")
    Y, S, C0 = res["Cy"], res["Cs"], res["C0"]
    b = sum(Y[i]["clean"] and not S[i]["clean"] for i in ids)
    c = sum(S[i]["clean"] and not Y[i]["clean"] for i in ids)
    print(f"Cy vs Cs on clean: b={b}, c={c}, one-sided sign p={sign_p(b, c):.3f} (primary)")
    for v in ("degraded", "no_object", "anatomy"):
        print(f"  {v}: C0 {sum(C0[i]['verdict'] == v for i in ids)}, Cs {sum(S[i]['verdict'] == v for i in ids)}, "
              f"Cy {sum(Y[i]['verdict'] == v for i in ids)}")
    bs = sum(not S[i]["within_r_fail"] and C0[i]["within_r_fail"] for i in ids)
    cs = sum(S[i]["within_r_fail"] and not C0[i]["within_r_fail"] for i in ids)
    print(f"Cs vs C0 on within-R (reported; R differs): b={bs}, c={cs}, one-sided sign p={sign_p(bs, cs):.3f}")
    print("reading:", e1y_reading(tot["Cy"]["ok"], tot["Cy"]["within_r_fail"], tot["Cs"]["within_r_fail"], b, c,
                                  tot["Cy"]["copied"], tot["Cs"]["copied"]))


# ------------------------------------------------------------------------- E1k ---
E1K_FOLLOWUPS = {"e1k_open": "O", "e1k_old": "Xo", "e1k_r": "XR"}
E1K_ARMS = (("O", "out_e1k_open"), ("Xo", "out_e1k_old"), ("XR", "out_e1k_r"))


def e1k_cells(c, arm, R, win):
    """Source cells isolated in arm O / Xo / XR (MODERN_BASE_EVAL "E1k"): none / touching old_y / touching R_y."""
    from PIL import Image  # noqa: PLC0415
    from e1k_isolate import cells_for  # noqa: PLC0415
    from e1y_maps import LAYERS_Y  # noqa: PLC0415
    from flux2_klein_model import model_size  # noqa: PLC0415
    x0, y0, x1, y1 = win
    wh = model_size(x1 - x0, y1 - y0, area=MODEL_AREA)
    if arm == "O":
        return cells_for(np.zeros_like(R), win, wh)
    if arm == "Xo":
        old = np.asarray(Image.open(LAYERS_Y / f"{stem(c)}_old.png")) >= 128
        if (old & ~R).any():
            raise SystemExit(f"{c['id']}: old_y reaches outside R_y")
        return cells_for(old, win, wh)
    if arm == "XR":
        return cells_for(R, win, wh)
    raise ValueError(arm)


def generate_e1k(args, s, prompts, cases, fu):
    """E1k arms: exactly E1y's Cy (E1b LoRA, construction map, R_y, window, MAP_SUFFIX, E1b settings), with the
    isolation processors installed in every arm; only the isolated source cells differ (bench/e1k_isolate.py)."""
    from PIL import Image  # noqa: PLC0415
    import e1k_isolate  # noqa: PLC0415
    import render_adapter as ra  # noqa: PLC0415
    from map_lora import is_gated  # noqa: PLC0415
    arm = E1K_FOLLOWUPS[fu]
    if not args.lora:
        raise SystemExit(f"--followup {fu} needs --lora <E1b LoRA dir>")
    if is_gated(args.lora) or ra.is_e1r(args.lora):
        raise SystemExit(f"{args.lora} is a gated or E1r LoRA: E1k uses the E1b map LoRA, as E1y's Cy")
    ra.refuse_adapter(args.lora, f"--followup {fu}")
    s = dict(s, repo=args.repo_base, steps=E1B_STEPS, guidance=E1B_GUIDANCE, lora=args.lora, e1k_arm=arm)
    pipe = load_pipe(s["repo"], args.offload)
    pipe.load_lora_weights(s["lora"])
    st = e1k_isolate.install(pipe.transformer)              # after the LoRA: it touches linears, not processors
    blocks = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    cfg = s["guidance"] > 1 and not getattr(pipe.config, "is_distilled", False)
    out = OUT / f"out_{fu}"
    out.mkdir(parents=True, exist_ok=True)
    log = (OUT / f"generate_{fu}.jsonl").open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    for c in cases:
        p = out / f"{stem(c)}_recipe.png"
        if p.exists():
            continue
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        R, win, lay = e1y_inputs(c, "e1y_constr", src)
        ref_map = layout_map(src, R, lay)
        cells = e1k_cells(c, arm, R, win)
        st.set_cells(cells)
        img = inpaint(pipe, src, R, win, prompt_for(prompts, c["id"], "recipe") + MAP_SUFFIX, s["steps"],
                      s["guidance"], ref_map=ref_map)
        want = (2 if cfg else 1) * s["steps"] * blocks
        if st.calls != want:
            raise SystemExit(f"E1k: mask applied in {st.calls} attention calls, expected {want}")
        Image.fromarray(img).save(p)
        log.write(json.dumps({"id": c["id"], "arm": "recipe", "followup": fu, "settings": s, "window": win,
                              "cells": int(cells.sum()), "of": int(cells.size), "mask_calls": st.calls,
                              "script_sha": me}) + "\n")
        log.flush()
        print(f"  {stem(c)} {fu}: {int(cells.sum())}/{cells.size} source cells isolated")


def panels_e1k(args):
    """E1k sitting: O, Xo, XR on 30 cases, 90 panels, E1y's rubric."""
    panels_three(E1K_ARMS, SHUFFLE_SEED + 9, "blind_e1k",
                 extra=f"`degraded` includes {E1R_DEGRADED} (the E1d review's standard); ")


def e1k_kept(verdict, limb):
    """E1k's primary outcome: the old arm survives = verdict anatomy, or limb added / shared (old arm kept beside a
    new one) or unchanged (old arm still in its old pose, no new arm). Amended before any image (advisor)."""
    return verdict == "anatomy" or limb in WITHIN_R_LIMBS or limb == "unchanged"


E1K_GUARDS = ("no_object", "residue", "map colour", "degraded", "removed")
E1K_NO_OLD = ("T-army-flag", "T-hsm1-balloon", "T-nasdaq-mic", "T-spb1-helmet")   # no old_y: Xo is O


def e1k_reading(b, c, failed_guards):
    """E1k rule (MODERN_BASE_EVAL "E1k", fixed before any image). b, c: Xo vs O on kept (b = O kept, Xo not)."""
    if not (b - c >= 4 and sign_p(b, c) <= 0.05):
        return ("KILL: isolating the source cells over old_y does not remove kept old arms -> source-token copying "
                "is dropped as the fix (caveat: VAE latents carry some neighbouring / global pixels); step 3 data "
                "teaches removal without relying on hiding the source")
    if failed_guards:
        return (f"MECHANISM SUPPORTED, MASK NOT USABLE ({', '.join(failed_guards)} rose by more than "
                f"{E1D_WITHIN_MARGIN}): the old arm is read from the source, but hiding it costs; step 3 teaches "
                "the removal instead")
    return ("SUPPORTED: kept old arms are read from the source tokens; isolating old_y joins the inference recipe "
            "and step 3 keeps it")


def score_e1k(args):
    from PIL import Image  # noqa: PLC0415
    d = OUT / "blind_e1k"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    if any(led[k["panel"]]["verdict"] not in VERDICTS or led[k["panel"]]["limb"] not in LIMBS for k in key):
        raise SystemExit("some panels lack a valid verdict / limb")
    res = {a: {} for a, _ in E1K_ARMS}
    for k in key:
        e = led[k["panel"]]
        res[k["arm"]][k["id"]] = {"verdict": e["verdict"], "limb": e["limb"], "kept": e1k_kept(e["verdict"], e["limb"]),
                                  "colour": "map colour" in e.get("notes", "").lower(),
                                  "ok": e["verdict"] in EDIT_OK, "clean": e1d_clean(e["verdict"], e["limb"])}
    ids = [c["id"] for c in load_cases()]
    for i in E1K_NO_OLD:                  # Xo == O by construction: bit-identical outputs, O's verdict for both
        c_ = {c["id"]: c for c in load_cases()}[i]
        a_, b_ = (np.asarray(Image.open(OUT / sub / f"{stem(c_)}_recipe.png")) for sub in ("out_e1k_open", "out_e1k_old"))
        if not np.array_equal(a_, b_):
            raise SystemExit(f"{i}: Xo differs from O with no cells isolated; the masked path is not deterministic")
        res["Xo"][i] = dict(res["O"][i])

    def count(a, f):
        if f == "removed":
            return sum(res[a][i]["limb"] == "removed" for i in ids)
        if f == "map colour":
            return sum(res[a][i]["colour"] for i in ids)
        if f in ("kept", "ok", "clean"):
            return sum(res[a][i][f] for i in ids)
        return sum(res[a][i]["verdict"] == f for i in ids)
    for a, _ in E1K_ARMS:
        print(f"arm {a}: kept {count(a, 'kept')}/30, edit-right {count(a, 'ok')}/30, clean {count(a, 'clean')}/30, "
              f"map colour {count(a, 'map colour')}/30, {dict(Counter(res[a][i]['verdict'] for i in ids))}")
    O = res["O"]
    for a in ("Xo", "XR"):
        X = res[a]
        b = sum(O[i]["kept"] and not X[i]["kept"] for i in ids)
        c = sum(X[i]["kept"] and not O[i]["kept"] for i in ids)
        print(f"{a} vs O on kept: b={b}, c={c}, one-sided sign p={sign_p(b, c):.3f}"
              + (" (primary)" if a == "Xo" else " (secondary)"))
        gs = E1K_GUARDS + (("identity",) if a == "XR" else ())
        failed = [g for g in gs if count(a, g) > count("O", g) + E1D_WITHIN_MARGIN]
        shown = ", ".join(f"{g} {count(a, g)} vs {count('O', g)}" for g in gs)
        print(f"  guards {shown}; failed: {failed}")
        print(f"  reading ({a}):", e1k_reading(b, c, failed))
    # kernel check (reported): O against E1y's Cy, same inputs, masked vs stock attention kernel
    diffs = []
    for cc in load_cases():
        po, py = OUT / "out_e1k_open" / f"{stem(cc)}_recipe.png", OUT / "out_e1y_constr" / f"{stem(cc)}_recipe.png"
        if po.exists() and py.exists():
            R = np.asarray(Image.open((OUT / "regions_y") / f"{stem(cc)}.png")) >= 128
            dd = np.abs(np.asarray(Image.open(po).convert("RGB"), int) - np.asarray(Image.open(py).convert("RGB"), int))
            diffs.append(float(dd.mean(2)[R].mean()))
    if diffs:
        print(f"kernel check, O vs E1y Cy inside R: mean abs diff {np.mean(diffs):.1f} (max {max(diffs):.1f}), "
              f"n={len(diffs)}")


def wide_masks(R_recipe: np.ndarray, R_inst: np.ndarray):
    """E1w: generate on the target's instance region | recipe R; keep recipe R."""
    return R_recipe | R_inst, R_recipe


def generate_wide(args, s, regions, prompts, cases):
    """E1w arm W: E1b-zero frozen (settings, prompt + map sentence, the saved map image,
    window, seed); only the generate mask (person | R) and the keep mask (R) change."""
    from PIL import Image  # noqa: PLC0415
    rd, mdir, out = OUT / "regions", OUT / "out_map", OUT / "out_wide"
    need = [p for c in cases for p in (rd / f"{stem(c)}_recipe.png", rd / f"{stem(c)}_inst.png",
                                       mdir / f"{stem(c)}_map.png") if not p.exists()]
    if need:
        raise SystemExit(f"missing inputs (regions from --regions, maps from E1b-zero): {need[:3]} "
                         f"... ({len(need)})")
    pipe = load_pipe(s["repo"], args.offload)
    out.mkdir(parents=True, exist_ok=True)
    log = (OUT / "generate_wide.jsonl").open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    for c in cases:
        p = out / f"{stem(c)}_recipe.png"
        if p.exists():
            continue
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        if not (out / f"{stem(c)}_source.png").exists():
            Image.fromarray(src).save(out / f"{stem(c)}_source.png")
        R = np.asarray(Image.open(rd / f"{stem(c)}_recipe.png")) >= 128
        I = np.asarray(Image.open(rd / f"{stem(c)}_inst.png")) >= 128
        gen_m, keep_m = wide_masks(R, I)
        ref_map = np.asarray(Image.open(mdir / f"{stem(c)}_map.png").convert("RGB"))
        if not (ref_map == layout_map(src, R, load_inputs(c)[1])).all():
            raise SystemExit(f"{stem(c)}: saved E1b-zero map differs from the recomputed one")
        win = tuple(regions[c["id"]]["window"])
        x0, y0, x1, y1 = win
        if gen_m.sum() != gen_m[y0:y1, x0:x1].sum():
            raise SystemExit(f"{stem(c)}: generate mask leaves the crop window")
        prompt = prompt_for(prompts, c["id"], "recipe") + MAP_SUFFIX
        img = inpaint(pipe, src, gen_m, win, prompt, s["steps"], s["guidance"], ref_map=ref_map,
                      keep=keep_m)
        Image.fromarray(img).save(p)
        Image.fromarray(gen_m.astype(np.uint8) * 255).save(out / f"{stem(c)}_genmask.png")
        log.write(json.dumps({"id": c["id"], "followup": "wide", "settings": s, "window": win,
                              "gen_frac": float(gen_m.mean()), "keep_frac": float(keep_m.mean()),
                              "script_sha": me}) + "\n")
        log.flush()
        print(f"  {stem(c)} wide: done (generate {gen_m.sum()} px, keep {keep_m.sum()} px)")


def generate_e1m(args, s, regions, prompts, cases, fu):
    """E1m arms O (outline) / G (greymap): E1b-zero frozen (settings, recipe R, window, prompt,
    seed); only the map image (and, for G, the greyed reference) changes."""
    from PIL import Image  # noqa: PLC0415
    rd, mdir, out = OUT / "regions", OUT / "out_map", OUT / f"out_{fu}"
    need = [p for c in cases for p in (rd / f"{stem(c)}_recipe.png", mdir / f"{stem(c)}_map.png")
            if not p.exists()]
    if need:
        raise SystemExit(f"missing inputs (regions from --regions, maps from E1b-zero): {need[:3]} "
                         f"... ({len(need)})")
    pipe = load_pipe(s["repo"], args.offload)
    out.mkdir(parents=True, exist_ok=True)
    log = (OUT / f"generate_{fu}.jsonl").open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    for c in cases:
        p = out / f"{stem(c)}_recipe.png"
        if p.exists():
            continue
        src, layers = load_inputs(c)[:2]
        if not (out / f"{stem(c)}_source.png").exists():
            Image.fromarray(src).save(out / f"{stem(c)}_source.png")
        R = np.asarray(Image.open(rd / f"{stem(c)}_recipe.png")) >= 128
        win = tuple(regions[c["id"]]["window"])
        prompt = prompt_for(prompts, c["id"], "recipe")
        if fu == "outline":
            ref_map, prompt = outline_map(src, R, layers), prompt + OUTLINE_SUFFIX
            Image.fromarray(ref_map).save(out / f"{stem(c)}_map.png")
        else:
            ref_map = np.asarray(Image.open(mdir / f"{stem(c)}_map.png").convert("RGB"))
            if not (ref_map == layout_map(src, R, layers)).all():
                raise SystemExit(f"{stem(c)}: saved E1b-zero map differs from the recomputed one")
            prompt += MAP_SUFFIX
        img = inpaint(pipe, src, R, win, prompt, s["steps"], s["guidance"],
                      grey_ref=fu == "greymap", ref_map=ref_map)
        Image.fromarray(img).save(p)
        log.write(json.dumps({"id": c["id"], "followup": fu, "settings": s, "window": win,
                              "script_sha": me}) + "\n")
        log.flush()
        print(f"  {stem(c)} {fu}: done")


# ------------------------------------------------------------ judging ------
def panels(args):
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = {c["id"]: c for c in load_cases()}
    regions = json.loads((OUT / "regions.json").read_text())
    tags = json.loads((OUT / "tags.json").read_text())
    items = []
    for cid, c in cases.items():
        for a in ARMS:
            p = OUT / "out" / f"{stem(c)}_{a}.png"
            if p.exists():
                items.append((cid, a, p))
            elif regions.get(cid, {}).get("arms", {}).get(a) is not None:
                raise SystemExit(f"missing output {p}")
    random.Random(SHUFFLE_SEED).shuffle(items)
    d = OUT / "blind"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, a, p) in enumerate(items):
        c = cases[cid]
        pid = f"panel_{n:04d}"
        panel(Image.open(c["image"]), Image.open(p), c["target"], c["instruction"]).save(d / f"{pid}.png")
        ledger.append({"panel": pid, "verdict": None, "limb": None, "notes": "",
                       "instruction": c["instruction"]})
        key.append({"panel": pid, "id": cid, "arm": a, "domain": c["domain"],
                    "repose": tags[cid]["repose"]})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; fill verdict + limb in ledger.json; do not open key.json")
    print("verdicts, first that applies: " + " > ".join(VERDICTS))


E1B_STEPS, E1B_GUIDANCE = 28, 4.0            # base-4B settings, pre-registered for arms B / C
E1B_ARMS = (("A", "out_map"), ("B", "out_map_base"), ("C", "out_map_lora"))


def panels_e1b(args):
    """E1b trained sitting: arms A (E1b-zero outputs, re-judged), B, C — 90 panels."""
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = {c["id"]: c for c in load_cases()}
    items = [(cid, arm, OUT / sub / f"{stem(c)}_recipe.png") for cid, c in cases.items()
             for arm, sub in E1B_ARMS]
    miss = [str(p) for _, _, p in items if not p.exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:3]} ... ({len(miss)})")
    random.Random(SHUFFLE_SEED + 3).shuffle(items)
    d = OUT / "blind_e1b"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, arm, p) in enumerate(items):
        c = cases[cid]
        pid = f"panel_{n:04d}"
        panel(Image.open(c["image"]), Image.open(p), c["target"], c["instruction"]).save(d / f"{pid}.png")
        ledger.append({"panel": pid, "verdict": None, "limb": None, "notes": "",
                       "instruction": c["instruction"]})
        key.append({"panel": pid, "id": cid, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; same rubric, write 'map colour' in notes where the map's "
          f"flat colours show; do not open key.json")


def e1b_reading(edit_right_c, within_r_c, b_ca, c_ca, b_cb, c_cb):
    """E1b trained rule (MODERN_BASE_EVAL.md, fixed before any training data)."""
    beats = lambda b, c: b - c >= 4 and sign_p(b, c) <= 0.05      # noqa: E731
    if edit_right_c >= PASS_EDIT_RIGHT and within_r_c <= PASS_WITHIN_R:
        return "PASS -> the image side of the demo is done; E3"
    if beats(b_ca, c_ca) and beats(b_cb, c_cb):
        return "LoRA helps, not enough -> one scaled iteration, pre-registered before it runs"
    if beats(b_ca, c_ca):
        return "C beats A but not B: the gain is the base model, not the LoRA; the demo uses B"
    return "KILL: the image-side route is closed; the demo is the zero-shot pipeline (E1b-zero)"


def score_e1b(args):
    d = OUT / "blind_e1b"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    if any(led[k["panel"]]["verdict"] not in VERDICTS or led[k["panel"]]["limb"] not in LIMBS
           for k in key):
        raise SystemExit("some panels lack a valid verdict / limb")
    res = {a: {} for a, _ in E1B_ARMS}
    for k in key:
        e = led[k["panel"]]
        res[k["arm"]][k["id"]] = dict(g_outcome(e["verdict"], e["limb"]), verdict=e["verdict"],
                                      copied="map colour" in e.get("notes", "").lower())
    ids = [c["id"] for c in load_cases()]
    for a, _ in E1B_ARMS:
        r = res[a]
        print(f"arm {a}: edit-right {sum(r[i]['ok'] for i in ids)}/30, within-R fail "
              f"{sum(r[i]['within_r_fail'] for i in ids)}/30, map colour "
              f"{sum(r[i]['copied'] for i in ids)}/30, {dict(Counter(r[i]['verdict'] for i in ids))}")
    C = res["C"]

    def pair(other):
        o = res[other]
        b = sum(not C[i]["within_r_fail"] and o[i]["within_r_fail"] for i in ids)
        c = sum(C[i]["within_r_fail"] and not o[i]["within_r_fail"] for i in ids)
        print(f"  C vs {other}: b={b}, c={c}, one-sided sign p={sign_p(b, c):.3f}")
        return b, c
    (b_ca, c_ca), (b_cb, c_cb) = pair("A"), pair("B")
    print("reading:", e1b_reading(sum(C[i]["ok"] for i in ids), sum(C[i]["within_r_fail"] for i in ids),
                                  b_ca, c_ca, b_cb, c_cb))


E1D_ARMS = (("A", "out_map"), ("C", "out_map_lora"), ("D", "out_map_gated"))
E1D_WITHIN_MARGIN = 3        # D's within-R failures may exceed C's by at most 3


def panels_e1d(args):
    """E1d sitting: arms A (E1b-zero) and C (E1b LoRA), both re-judged, and D (gated map LoRA): 90 panels."""
    panels_three(E1D_ARMS, SHUFFLE_SEED + 6, "blind_e1d")


def panels_three(arms, seed, dname, extra=""):
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = {c["id"]: c for c in load_cases()}
    items = [(cid, arm, OUT / sub / f"{stem(c)}_recipe.png") for cid, c in cases.items()
             for arm, sub in arms]
    miss = [str(p) for _, _, p in items if not p.exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:3]} ... ({len(miss)})")
    random.Random(seed).shuffle(items)
    d = OUT / dname
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, arm, p) in enumerate(items):
        c = cases[cid]
        pid = f"panel_{n:04d}"
        panel(Image.open(c["image"]), Image.open(p), c["target"], c["instruction"]).save(d / f"{pid}.png")
        ledger.append({"panel": pid, "verdict": None, "limb": None, "notes": "",
                       "instruction": c["instruction"]})
        key.append({"panel": pid, "id": cid, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; E1b rubric; the map's flat colours visible inside R = `residue` (never "
          f"`degraded`) and write 'map colour' in notes; check every edited person for a kept old arm; "
          f"{extra}do not open key.json")


def e1d_clean(verdict, limb):
    """E1d's primary outcome: edit-right, verdict clean, and no within-R failure (a kept old arm, limb
    added / shared, is not clean even when the verdict says clean)."""
    o = g_outcome(verdict, limb)
    return o["ok"] and not o["within_r_fail"] and verdict == "clean"


def e1d_reading(er_d, wr_d, wr_c, b_clean, c_clean, colour_d, colour_a):
    """E1d rule (MODERN_BASE_EVAL "E1d", fixed before any E1d training). Paired counts are D vs C on `clean`."""
    beats = lambda b, c: b - c >= 4 and sign_p(b, c) <= 0.05      # noqa: E731
    if er_d >= PASS_EDIT_RIGHT and wr_d <= PASS_WITHIN_R:
        return "PASS: D meets E1b's bar -> the image side reopens with arm D"
    if colour_d >= colour_a:
        return (f"KILL (paint guard): D shows map colour in {colour_d}/30, not below A's {colour_a}; the gate or "
                f"the mask let the paint back")
    if beats(b_clean, c_clean) and wr_d <= wr_c + E1D_WITHIN_MARGIN:
        return ("SUPPORTED, not enough: the gated, masked LoRA keeps the base look (more clean than C) without "
                "losing the layout reading; any next step is pre-registered first")
    return "KILL: a map-only LoRA with a trained mask does not fix the render look; the image side stays closed"


def score_e1d(args):
    score_three(E1D_ARMS, "blind_e1d", "D", e1d_reading)


E1R_ARMS = (("A", "out_map"), ("C", "out_map_lora"), ("E", "out_map_lora_r"))
E1R_DEGRADED = ("thin or flat rendered arm, extra or fused fingers, card-flat or plate-flat object, plastic / "
                "untextured render shading on the new parts")


def panels_e1r(args):
    """E1r sitting: A and C re-judged beside E (C trained with the render-look adapter, adapter dropped): 90 panels."""
    panels_three(E1R_ARMS, SHUFFLE_SEED + 7, "blind_e1r",
                 extra=f"`degraded` includes {E1R_DEGRADED} (the E1d review's standard); ")


def e1r_reading(er_e, wr_e, wr_c, b_clean, c_clean, colour_e, colour_a):
    """E1r rule (MODERN_BASE_EVAL "E1r", fixed before any E1r training): E1d's rule with E in D's place."""
    beats = lambda b, c: b - c >= 4 and sign_p(b, c) <= 0.05      # noqa: E731
    if er_e >= PASS_EDIT_RIGHT and wr_e <= PASS_WITHIN_R:
        return "PASS: E meets E1b's bar -> the image side reopens with arm E"
    if colour_e >= colour_a:
        return (f"KILL (paint guard): E shows map colour in {colour_e}/30, not below A's {colour_a}; dropping the "
                f"adapter let the paint back")
    if beats(b_clean, c_clean) and wr_e <= wr_c + E1D_WITHIN_MARGIN:
        return ("SUPPORTED, not enough: the adapter took the render look (more clean than C) without losing the "
                "layout reading; any next step is pre-registered first")
    return ("KILL: a render-look adapter does not separate the look from the edit; the image side stays closed "
            "except route 3 (real targets built in reverse), which needs its own pre-registration")


def score_e1r(args):
    score_three(E1R_ARMS, "blind_e1r", "E", e1r_reading)


def score_three(arms, dname, new, reading_fn):
    d = OUT / dname
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    if any(led[k["panel"]]["verdict"] not in VERDICTS or led[k["panel"]]["limb"] not in LIMBS for k in key):
        raise SystemExit("some panels lack a valid verdict / limb")
    res = {a: {} for a, _ in arms}
    for k in key:
        e = led[k["panel"]]
        o = g_outcome(e["verdict"], e["limb"])
        res[k["arm"]][k["id"]] = dict(o, verdict=e["verdict"], clean=e1d_clean(e["verdict"], e["limb"]),
                                      copied="map colour" in e.get("notes", "").lower())
    ids = [c["id"] for c in load_cases()]
    tot = {a: {f: sum(res[a][i][f] for i in ids) for f in ("ok", "within_r_fail", "clean", "copied")}
           for a, _ in arms}
    for a, _ in arms:
        t = tot[a]
        print(f"arm {a}: edit-right {t['ok']}/30, within-R fail {t['within_r_fail']}/30, clean {t['clean']}/30, "
              f"map colour {t['copied']}/30, {dict(Counter(res[a][i]['verdict'] for i in ids))}")
    D, C, A = res[new], res["C"], res["A"]
    b = sum(D[i]["clean"] and not C[i]["clean"] for i in ids)
    c = sum(C[i]["clean"] and not D[i]["clean"] for i in ids)
    print(f"{new} vs C on clean: b={b}, c={c}, one-sided sign p={sign_p(b, c):.3f} (primary)")
    print(f"within-R failures {new} {tot[new]['within_r_fail']} vs C {tot['C']['within_r_fail']} "
          f"({new} may be at most C + {E1D_WITHIN_MARGIN})")
    ba = sum(not D[i]["within_r_fail"] and A[i]["within_r_fail"] for i in ids)
    ca = sum(D[i]["within_r_fail"] and not A[i]["within_r_fail"] for i in ids)
    print(f"{new} vs A on within-R (reported): b={ba}, c={ca}, one-sided sign p={sign_p(ba, ca):.3f}")
    print("reading:", reading_fn(tot[new]["ok"], tot[new]["within_r_fail"], tot["C"]["within_r_fail"], b, c,
                                 tot[new]["copied"], tot["A"]["copied"]))


FIT_LABELS = ("ok", "size", "style", "pose", "join", "na")
E1W_ARMS = (("A", "out_map"), ("W", "out_wide"))


def panels_wide(args):
    """E1w sitting: arm A (E1b-zero outputs, re-judged) + arm W, 60 panels."""
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = {c["id"]: c for c in load_cases()}
    items = [(cid, arm, OUT / sub / f"{stem(c)}_recipe.png") for cid, c in cases.items()
             for arm, sub in E1W_ARMS]
    miss = [str(p) for _, _, p in items if not p.exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:3]} ... ({len(miss)})")
    random.Random(SHUFFLE_SEED + 4).shuffle(items)
    d = OUT / "blind_wide"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, arm, p) in enumerate(items):
        c = cases[cid]
        pid = f"panel_{n:04d}"
        panel(Image.open(c["image"]), Image.open(p), c["target"], c["instruction"]).save(d / f"{pid}.png")
        ledger.append({"panel": pid, "verdict": None, "limb": None, "fit": None, "notes": "",
                       "instruction": c["instruction"]})
        key.append({"panel": pid, "id": cid, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; verdict + limb as before, fit = list of {FIT_LABELS}; "
          f"map paint or a seam at R's border is `residue`; do not open key.json")


def fit_ok(fit) -> bool:
    return list(fit) == ["ok"]


def w_reading(b, c, within_w, within_a):
    """E1w rule (MODERN_BASE_EVAL.md "E1w", fixed before any E1w image)."""
    gain = b - c >= 4 and sign_p(b, c) <= 0.05
    if gain and within_w <= within_a + 2:
        return "generating wide helps: the demo uses W"
    if gain:
        return "trade-off, no win (fit better, more failures inside R): keep A"
    return "drop the whole-instance idea; next work goes to the map encoding"


def score_wide(args):
    d = OUT / "blind_wide"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    bad = [k["panel"] for k in key if led[k["panel"]]["verdict"] not in VERDICTS
           or led[k["panel"]]["limb"] not in LIMBS or not led[k["panel"]].get("fit")
           or any(f not in FIT_LABELS for f in led[k["panel"]]["fit"])]
    if bad:
        raise SystemExit(f"panels lacking a valid verdict / limb / fit: {bad[:5]} ({len(bad)})")
    res = {a: {} for a, _ in E1W_ARMS}
    for k in key:
        e = led[k["panel"]]
        res[k["arm"]][k["id"]] = dict(g_outcome(e["verdict"], e["limb"]), verdict=e["verdict"],
                                      fit=fit_ok(e["fit"]), labels=e["fit"],
                                      seam="seam" in e.get("notes", "").lower())
    ids = [c["id"] for c in load_cases()]
    for a, _ in E1W_ARMS:
        r = res[a]
        print(f"arm {a}: fits {sum(r[i]['fit'] for i in ids)}/30, edit-right "
              f"{sum(r[i]['ok'] for i in ids)}/30, within-R fail {sum(r[i]['within_r_fail'] for i in ids)}/30, "
              f"seams {sum(r[i]['seam'] for i in ids)}, labels "
              f"{dict(Counter(l for i in ids for l in r[i]['labels']))}")
    W, A = res["W"], res["A"]
    b = sum(W[i]["fit"] and not A[i]["fit"] for i in ids)
    c = sum(A[i]["fit"] and not W[i]["fit"] for i in ids)
    ww, wa = sum(W[i]["within_r_fail"] for i in ids), sum(A[i]["within_r_fail"] for i in ids)
    print(f"paired on arm fit: W fits & A not b={b}, reverse c={c}, one-sided sign p={sign_p(b, c):.3f}")
    print(f"within-R failures W {ww} vs A {wa} (W may be at most A + 2)")
    print("reading:", w_reading(b, c, ww, wa))


E1M_ARMS = (("A", "out_map"), ("O", "out_outline"), ("G", "out_greymap"))


def panels_e1m(args):
    """E1m sitting: arm A (E1b-zero outputs, re-judged) + arms O and G, 90 panels."""
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = {c["id"]: c for c in load_cases()}
    items = [(cid, arm, OUT / sub / f"{stem(c)}_recipe.png") for cid, c in cases.items()
             for arm, sub in E1M_ARMS]
    miss = [str(p) for _, _, p in items if not p.exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:3]} ... ({len(miss)})")
    random.Random(SHUFFLE_SEED + 5).shuffle(items)
    d = OUT / "blind_e1m"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, arm, p) in enumerate(items):
        c = cases[cid]
        pid = f"panel_{n:04d}"
        panel(Image.open(c["image"]), Image.open(p), c["target"], c["instruction"]).save(d / f"{pid}.png")
        ledger.append({"panel": pid, "verdict": None, "limb": None, "fit": None, "notes": "",
                       "instruction": c["instruction"]})
        key.append({"panel": pid, "id": cid, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; verdict + limb as before, fit = list of {FIT_LABELS}; "
          f"write `map colour` in notes if map paint / outlines show in R; do not open key.json")


def m2_reading(b, c, edit_right_arm, edit_right_A):
    """E1m rule (MODERN_BASE_EVAL.md "E1m"), applied per arm against E1b-zero (arm A)."""
    if b - c >= 4 and sign_p(b, c) <= 0.05 and edit_right_arm >= edit_right_A - 2:
        return "beats E1b-zero: adopt it"
    return "does not beat E1b-zero"


def score_e1m(args):
    d = OUT / "blind_e1m"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    bad = [k["panel"] for k in key if led[k["panel"]]["verdict"] not in VERDICTS
           or led[k["panel"]]["limb"] not in LIMBS or not led[k["panel"]].get("fit")
           or any(f not in FIT_LABELS for f in led[k["panel"]]["fit"])]
    if bad:
        raise SystemExit(f"panels lacking a valid verdict / limb / fit: {bad[:5]} ({len(bad)})")
    res = {a: {} for a, _ in E1M_ARMS}
    for k in key:
        e = led[k["panel"]]
        res[k["arm"]][k["id"]] = dict(g_outcome(e["verdict"], e["limb"]), verdict=e["verdict"],
                                      fit=fit_ok(e["fit"]),
                                      copied="map colour" in e.get("notes", "").lower())
    ids = [c["id"] for c in load_cases()]
    er = {a: sum(res[a][i]["ok"] for i in ids) for a, _ in E1M_ARMS}
    for a, _ in E1M_ARMS:
        r = res[a]
        print(f"arm {a}: edit-right {er[a]}/30, within-R fail {sum(r[i]['within_r_fail'] for i in ids)}/30, "
              f"map colour {sum(r[i]['copied'] for i in ids)}, fits {sum(r[i]['fit'] for i in ids)}/30")
    A, adopt = res["A"], []
    for a in ("O", "G"):
        r = res[a]
        b = sum(not r[i]["within_r_fail"] and A[i]["within_r_fail"] for i in ids)
        c = sum(r[i]["within_r_fail"] and not A[i]["within_r_fail"] for i in ids)
        rd = m2_reading(b, c, er[a], er["A"])
        adopt.append(rd.startswith("beats"))
        print(f"{a} vs A paired on within-R: {a} right & A wrong b={b}, reverse c={c}, "
              f"one-sided sign p={sign_p(b, c):.3f}")
        print(f"reading {a}:", f"{a} {rd}")
    if not any(adopt):
        print("map-encoding route closed: the demo keeps E1b-zero")
    elif all(adopt):
        wo, wg = (sum(res[a][i]["within_r_fail"] for i in ids) for a in ("O", "G"))
        pick = "O" if wo < wg else "G"
        print(f"both beat E1b-zero: adopt the one with fewer within-R failures (tie: G, no model "
              f"change) -> {pick} (within-R fail O {wo}, G {wg})")


def panels_followup(args):
    """Follow-up sitting (E1g greyref / E1b-zero map): the 30 E1 recipe outputs and the 30
    follow-up recipe outputs, shuffled together and judged afresh in one sitting."""
    fu = args.followup
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = {c["id"]: c for c in load_cases()}
    items = [(cid, cond, OUT / sub / f"{stem(c)}_recipe.png") for cid, c in cases.items()
             for cond, sub in (("ref", "out"), (fu, f"out_{fu}"))]
    miss = [str(p) for _, _, p in items if not p.exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:3]} ... ({len(miss)})")
    random.Random(SHUFFLE_SEED + {"greyref": 1, "map": 2}[fu]).shuffle(items)
    d = OUT / f"blind_{fu}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, cond, p) in enumerate(items):
        c = cases[cid]
        pid = f"panel_{n:04d}"
        panel(Image.open(c["image"]), Image.open(p), c["target"], c["instruction"]).save(d / f"{pid}.png")
        ledger.append({"panel": pid, "verdict": None, "limb": None, "notes": "",
                       "instruction": c["instruction"]})
        key.append({"panel": pid, "id": cid, "cond": cond})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; same rubric; do not open key.json")


# E1g rule (MODERN_BASE_EVAL.md, "E1g", fixed before any grey-reference image):
# owner is drawn into R by construction, so an object not held by the named hand
# (wrong_owner, incl. floating) counts as a failure inside R here.
G_WITHIN_R_VERDICTS = ("no_object", "wrong_owner", "anatomy", "residue")


def g_outcome(v, limb):
    return {"ok": v in EDIT_OK,
            "within_r_fail": v in G_WITHIN_R_VERDICTS or limb in WITHIN_R_LIMBS}


def g_reading(edit_right, within_r, b, c):
    p = sign_p(b, c)
    helps = b - c >= 4 and p <= 0.05
    if edit_right >= PASS_EDIT_RIGHT and within_r <= PASS_WITHIN_R:
        return "PASS: with the reference greyed, a right region is enough (non-inferiority, oracle R)"
    if within_r >= E1B_WITHIN_R:
        return ("copying from the reference was not the cause (or not the only one) -> E1b "
                + ("(greying still helped)" if helps else "(greying did not help)"))
    return "inconclusive -> E1b" + (" (greying helped)" if helps else "")


def m_reading(edit_right, within_r, b, c, copied):
    """E1b-zero rule (MODERN_BASE_EVAL.md, "E1b-zero", fixed before any map image)."""
    p = sign_p(b, c)
    tail = f" (map colours copied in {copied}/30)" if copied >= 10 else ""
    if edit_right >= PASS_EDIT_RIGHT and within_r <= PASS_WITHIN_R:
        return "PASS: a zero-shot layout map is enough (oracle R and map) -> E3" + tail
    if b - c >= 4 and p <= 0.05:
        return "map helps but is not enough -> E0 renders + map-conditioned LoRA (E1b trained)" + tail
    if b - c <= 2:
        return ("map not used (or hurts) zero-shot -> E0 + LoRA once; if a trained map also does "
                "not help, the image-side route is closed" + tail)
    return "inconclusive -> E0 + LoRA (E1b trained)" + tail


def score_followup(args):
    fu = args.followup
    d = OUT / f"blind_{fu}"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    if any(led[k["panel"]]["verdict"] not in VERDICTS or led[k["panel"]]["limb"] not in LIMBS
           for k in key):
        raise SystemExit("some panels lack a valid verdict / limb")
    res = {"ref": {}, fu: {}}
    for k in key:
        e = led[k["panel"]]
        res[k["cond"]][k["id"]] = dict(g_outcome(e["verdict"], e["limb"]), verdict=e["verdict"],
                                       copied="map colour" in e.get("notes", "").lower())
    ids = [c["id"] for c in load_cases()]
    for cond in res:
        r = res[cond]
        print(f"{cond:<8} edit-right {sum(r[i]['ok'] for i in ids)}/30, within-R fail "
              f"{sum(r[i]['within_r_fail'] for i in ids)}/30, "
              f"{dict(Counter(r[i]['verdict'] for i in ids))}")
    gr, rf = res[fu], res["ref"]
    b = sum(not gr[i]["within_r_fail"] and rf[i]["within_r_fail"] for i in ids)
    c = sum(gr[i]["within_r_fail"] and not rf[i]["within_r_fail"] for i in ids)
    print(f"paired on within-R: {fu} right & ref wrong b={b}, reverse c={c}, p={sign_p(b, c):.3f}")
    er, wr = sum(gr[i]["ok"] for i in ids), sum(gr[i]["within_r_fail"] for i in ids)
    if fu == "map":
        print("reading:", m_reading(er, wr, b, c, sum(gr[i]["copied"] for i in ids)))
    else:
        print("reading:", g_reading(er, wr, b, c))


def sign_p(b: int, c: int) -> float:
    """one-sided sign test P(X >= b), X ~ Bin(b + c, 1/2)."""
    n = b + c
    return 1.0 if n == 0 else sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def outcome(v, limb):
    return {"ok": v in EDIT_OK, "within_r_fail": v in WITHIN_R_VERDICTS or limb in WITHIN_R_LIMBS}


def reading(edit_right, within_r):
    if edit_right >= PASS_EDIT_RIGHT and within_r <= PASS_WITHIN_R:
        return ("PASS (non-inferiority with an oracle region): a right region is enough for a "
                "zero-shot inpainter on hold edits; not 'beats crop-box'")
    if within_r >= E1B_WITHIN_R:
        return "structure wrong inside R in most cases -> E1b (map guidance; build E0)"
    return "inconclusive: read no_repose vs repose"


def ablation(b, c):
    p = sign_p(b, c)
    if b - c >= 4 and p <= 0.05:
        return f"recipe better (b={b}, c={c}, p={p:.3f})"
    if abs(b - c) <= 2:
        return f"no difference (b={b}, c={c}): the part-level region adds nothing over this one"
    return f"inconclusive (b={b}, c={c}, p={p:.3f})"


def score(args):
    d = OUT / "blind"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    if any(led[k["panel"]]["verdict"] not in VERDICTS or led[k["panel"]]["limb"] not in LIMBS
           for k in key):
        raise SystemExit("some panels lack a valid verdict / limb")
    ids = [c["id"] for c in load_cases()]
    res = {a: {} for a in ARMS}
    for k in key:
        e = led[k["panel"]]
        res[k["arm"]][k["id"]] = dict(outcome(e["verdict"], e["limb"]), verdict=e["verdict"],
                                      repose=k["repose"], domain=k["domain"])
    for a in ARMS:                       # no region (unparseable VLM box) = fail
        for i in ids:
            res[a].setdefault(i, {"ok": False, "within_r_fail": True, "verdict": "no_region"})
    r = res["recipe"]
    er = sum(r[i]["ok"] for i in ids)
    wr = sum(r[i]["within_r_fail"] for i in ids)
    print(f"recipe: edit-right {er}/30 (crop-box {BASE_EDIT_RIGHT}/30), within-R failures "
          f"{wr}/30 (crop-box {BASE_WITHIN_R}/30)")
    print("reading:", reading(er, wr))
    for g in (False, True):
        s = [i for i in ids if r[i].get("repose") is g]
        print(f"  {'repose' if g else 'no_repose':<9} n={len(s)}: edit-right "
              f"{sum(r[i]['ok'] for i in s)}, within-R fail {sum(r[i]['within_r_fail'] for i in s)}")
    for dom in ("photo", "illustration", "painting"):
        s = [i for i in ids if r[i].get("domain") == dom]
        print(f"  {dom:<12} n={len(s)}: edit-right {sum(r[i]['ok'] for i in s)}")
    for a in ARMS:
        print(f"  {a:<7} verdicts: {dict(Counter(res[a][i]['verdict'] for i in ids))}")
    print("ablation (paired on within-R failure):")
    for a in ARMS[1:]:
        b = sum(not r[i]["within_r_fail"] and res[a][i]["within_r_fail"] for i in ids)
        c = sum(r[i]["within_r_fail"] and not res[a][i]["within_r_fail"] for i in ids)
        print(f"  recipe vs {a:<5}: {ablation(b, c)}")


# ------------------------------------------------------------ self-test ----
def _e1m_stub_check(src, R, lm, om):
    """inpaint() with a fake torch / model_size / pipe: arm G hands the pipeline the GREYED image
    and the filled map; arm O the untouched source and the outline map."""
    import types  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    seen = {}

    class FakePipe:
        def __call__(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(images=[Image.fromarray(np.zeros((kw["height"], kw["width"], 3),
                                                                           np.uint8))])
    tm = types.ModuleType("torch")
    tm.Generator = lambda dev: types.SimpleNamespace(manual_seed=lambda s: s)
    fm = types.ModuleType("flux2_klein_model")
    fm.model_size = lambda w, h, area=None: (w, h)
    saved = {k: sys.modules.get(k) for k in ("torch", "flux2_klein_model")}
    sys.modules.update(torch=tm, flux2_klein_model=fm)
    try:
        win = (2, 2, 38, 28)
        x0, y0, x1, y1 = win
        for grey, ref, want_img in ((True, lm, grey_inside(src, R)), (False, om, src)):
            seen.clear()
            inpaint(FakePipe(), src, R, win, "p", 4, 1.0, grey_ref=grey, ref_map=ref)
            assert (np.asarray(seen["image"]) == want_img[y0:y1, x0:x1]).all(), grey
            assert (np.asarray(seen["image_reference"]) == ref[y0:y1, x0:x1]).all(), grey
            assert (np.asarray(seen["mask_image"]) > 0).sum() == R[y0:y1, x0:x1].sum()
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def self_test():
    rng = np.random.default_rng(0)
    m = rng.random((40, 50)) > 0.97
    for d in (0, 1, 3, 6):
        yy, xx = np.mgrid[-d:d + 1, -d:d + 1]
        ref = np.zeros_like(m)
        pad = np.pad(m, d)
        for dy, dx in zip(*np.nonzero(xx ** 2 + yy ** 2 <= d * d)):
            ref |= pad[dy:dy + 40, dx:dx + 50]
        assert (disk_dilate(m, d) == ref).all(), d
    src = rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)
    gen = rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)
    R = box_mask((10, 5, 30, 25), (30, 40))
    out = composite_exact(src, gen, R)
    assert (out[~R] == src[~R]).all() and not (out[R] == src[R]).all()
    assert crop_window([R], (30, 40)) == (8, 3, 32, 27)
    assert brushedit_resize(1440, 1080) == (853, 640)
    assert parse_vlm_box("box: [100, 50, 200, 300]", (853, 640), (1706, 1280)) == (200, 100, 600, 700)
    assert parse_vlm_box("[1000, 5, 2, 3]", (853, 640), (853, 640)) is None   # 4 digits: BrushEdit's regex
    assert parse_vlm_box("no box", (1, 1), (1, 1)) is None
    assert "coordinnate [640 , 853]" in BRUSHEDIT_ADD_TEXT.format(instr="x", h=640, w=853)
    L = {"obj": box_mask((0, 0, 4, 4), (30, 40)), "new": box_mask((5, 5, 8, 8), (30, 40))}
    Rs = regions_for(L, box_mask((20, 20, 25, 25), (30, 40)), (20, 20, 30, 30), None, (30, 40))
    assert Rs["vlm"] is None and Rs["recipe"][0, 0] and Rs["inst"][22, 22] and Rs["bbox"][29, 29]
    assert dilation_radius(1440, 1080) == 27
    assert abs(sign_p(6, 0) - 1 / 64) < 1e-12 and sign_p(0, 0) == 1.0
    assert ablation(6, 0).startswith("recipe better") and ablation(3, 2).startswith("no diff")
    assert ablation(5, 1).startswith("inconclusive")             # p = 0.109
    assert reading(24, 7).startswith("PASS") and reading(10, 15).startswith("structure")
    assert reading(22, 8).startswith("inconclusive")
    assert outcome("clean", "added") == {"ok": True, "within_r_fail": True}
    assert outcome("residue", "moved")["within_r_fail"] and not outcome("identity", "moved")["within_r_fail"]
    assert prompt_for({"a": {"core": "C", "person": "P"}}, "a", "inst") == "C P"
    assert prompt_for({"a": {"core": "C", "person": "P"}}, "a", "vlm") == "C"
    lm = layout_map(src, R, {"obj": box_mask((12, 8, 20, 20), (30, 40)),
                             "new": box_mask((18, 10, 26, 14), (30, 40))})
    assert (lm[~R] == src[~R]).all() and tuple(lm[6, 11]) == MAP_GREY
    assert tuple(lm[9, 13]) == MAP_OBJ and tuple(lm[12, 19]) == MAP_ARM
    assert m_reading(24, 7, 9, 0, 0).startswith("PASS")
    assert m_reading(18, 10, 8, 1, 0).startswith("map helps")
    assert m_reading(12, 13, 3, 2, 12).startswith("map not used") and "copied in 12/30" in m_reading(12, 13, 3, 2, 12)
    assert m_reading(15, 12, 5, 2, 0).startswith("inconclusive")
    assert e1b_reading(24, 7, 0, 0, 0, 0).startswith("PASS")
    assert e1b_reading(20, 10, 8, 1, 7, 0).startswith("LoRA helps")
    assert e1b_reading(20, 10, 8, 1, 2, 2).startswith("C beats A but not B")
    assert e1b_reading(15, 12, 3, 2, 6, 0).startswith("KILL")
    assert e1d_reading(24, 7, 8, 0, 0, 2, 9).startswith("PASS")
    assert e1d_reading(22, 9, 8, 10, 1, 3, 9).startswith("SUPPORTED")
    assert e1d_reading(22, 11, 8, 10, 1, 3, 9).startswith("SUPPORTED")         # C + 3 allowed
    assert e1d_reading(22, 12, 8, 10, 1, 3, 9).startswith("KILL")              # C + 4 not
    assert e1d_reading(22, 9, 8, 10, 1, 9, 9).startswith("KILL (paint guard)")
    assert e1d_reading(22, 9, 8, 6, 1, 3, 9).startswith("KILL")                # p(6, 1) = .0625
    assert e1d_reading(22, 9, 8, 5, 0, 3, 9).startswith("SUPPORTED")           # p(5, 0) = .031
    assert e1d_reading(22, 9, 8, 7, 1, 3, 9).startswith("SUPPORTED")           # p(7, 1) = .035
    assert e1d_reading(22, 9, 8, 8, 2, 3, 9).startswith("KILL")                # p(8, 2) = .055
    assert e1d_reading(22, 9, 8, 9, 2, 3, 9).startswith("SUPPORTED")           # p(9, 2) = .033
    for args_ in [(24, 7, 8, 0, 0, 2, 9), (22, 9, 8, 10, 1, 3, 9), (22, 12, 8, 10, 1, 3, 9), (22, 9, 8, 10, 1, 9, 9),
                  (22, 9, 8, 6, 1, 3, 9), (22, 9, 8, 7, 1, 3, 9), (22, 9, 8, 8, 2, 3, 9)]:
        assert e1r_reading(*args_).split(":")[0] == e1d_reading(*args_).split(":")[0], args_   # same rule
    assert e1r_reading(20, 10, 9, 1, 2, 2, 8).startswith("KILL: a render-look adapter")
    assert e1d_clean("clean", "moved") and not e1d_clean("clean", "added") and not e1d_clean("clean", "shared")
    assert not e1d_clean("degraded", "moved") and not e1d_clean("residue", "moved")
    gi = grey_inside(src, R)
    assert (gi[R] == 128).all() and (gi[~R] == src[~R]).all()
    assert g_outcome("wrong_owner", "moved")["within_r_fail"] and not outcome("wrong_owner", "moved")["within_r_fail"]
    assert g_reading(24, 7, 9, 0).startswith("PASS") and g_reading(10, 16, 0, 0).startswith("copying")
    assert "helped" in g_reading(18, 10, 8, 1) and g_reading(18, 10, 2, 2) == "inconclusive -> E1b"
    gm, km = wide_masks(R, box_mask((0, 0, 12, 12), (30, 40)))
    assert (km == R).all() and (gm == (R | box_mask((0, 0, 12, 12), (30, 40)))).all()
    wide_gen = rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)
    o = composite_exact(src, wide_gen, km)
    assert (o[~km] == src[~km]).all() and (o[gm & ~km] == src[gm & ~km]).all()
    assert fit_ok(["ok"]) and not fit_ok(["ok", "size"]) and not fit_ok(["na"])
    assert w_reading(6, 0, 12, 12).startswith("generating wide helps")
    assert w_reading(6, 0, 15, 12).startswith("trade-off")
    assert w_reading(5, 2, 10, 12).startswith("drop") and w_reading(5, 1, 10, 12).startswith("drop")  # p=0.109
    assert w_reading(6, 0, 14, 12).startswith("generating")                                        # A + 2 allowed
    Lo = {"obj": box_mask((12, 8, 20, 20), (30, 40)), "new": box_mask((14, 10, 28, 24), (30, 40))}
    om = outline_map(src, R, Lo)
    assert om.shape == src.shape and (om[~R] == src[~R]).all()
    new_in = Lo["new"] & R
    inner = ~disk_dilate(~new_in, 3)                     # erosion of the new layer inside R
    assert inner.any() and (om[inner & ~(Lo["obj"] & R)] == src[inner & ~(Lo["obj"] & R)]).all()
    assert tuple(om[10, 28 - 1]) == MAP_ARM and tuple(om[24 - 1, 20]) == MAP_ARM   # outline px: blue
    assert tuple(om[17, 22]) == tuple(src[17, 22])       # interior of the filled layer: source
    assert tuple(om[9, 13]) == MAP_OBJ and tuple(om[9, 16]) == MAP_OBJ             # obj outline: red
    oo = outline_map(src, R, {"obj": Lo["obj"]})
    assert tuple(oo[14, 15]) == tuple(src[14, 15]) and tuple(oo[8, 15]) == MAP_OBJ   # obj alone: edge red, interior source
    onedge = np.zeros(R.shape, bool)
    for nm in ("obj", "new"):
        mm = Lo[nm] & R
        onedge |= mm & disk_dilate(~mm, 3)
    assert (om[R & ~onedge] == src[R & ~onedge]).all()   # R pixels off every outline == source
    assert ((om != src).any(-1) & ~onedge).sum() == 0
    assert (outline_map(src, R, {}) == src).all()
    assert m2_reading(6, 0, 20, 20).endswith("adopt it") and m2_reading(6, 0, 20, 20).startswith("beats")
    assert m2_reading(5, 1, 20, 20) == "does not beat E1b-zero"                    # p = 0.109
    assert m2_reading(6, 0, 17, 20) == "does not beat E1b-zero"                    # edit-right drop of 3
    assert m2_reading(6, 0, 18, 20).startswith("beats")                            # drop of 2 allowed
    assert m2_reading(5, 1, 20, 20).startswith("does not") and m2_reading(5, 0, 20, 20).startswith("beats") and m2_reading(4, 0, 20, 20).startswith("does not")
    _e1m_stub_check(src, R, lm, om)
    _e1k_check()
    print("SELF-TEST OK")


def _e1k_check():
    """E1k: reading rule, and the isolated cells on the 30 real cases (CPU, from runs/e1/regions_y + layers_y)."""
    assert e1k_reading(5, 0, []).startswith("SUPPORTED")                         # p = .031
    assert e1k_reading(6, 1, []).startswith("KILL")                              # p = .0625
    assert e1k_reading(4, 0, []).startswith("KILL")                              # b - c < 4
    assert e1k_reading(7, 1, ["degraded"]).startswith("MECHANISM")               # p = .035
    assert e1k_kept("anatomy", "moved") and e1k_kept("clean", "added") and e1k_kept("wrong_owner", "unchanged")
    assert not e1k_kept("degraded", "moved") and not e1k_kept("clean", "removed")
    if not (OUT / "regions_y.json").exists():
        print("  (E1k cell check skipped: no runs/e1/regions_y.json)")
        return
    empty = []
    for c in load_cases():
        R, win, _ = e1y_inputs(c, "e1y_constr", None)
        co, cx, cr = (e1k_cells(c, a, R, win) for a in ("O", "Xo", "XR"))
        assert not co.any() and cr.any() and not (cx & ~cr).any(), c["id"]
        if not cx.any():
            empty.append(c["id"])
    assert sorted(empty) == ["T-army-flag", "T-hsm1-balloon", "T-nasdaq-mic", "T-spb1-helmet"], empty
    print(f"  E1k cells OK on 30 cases (Xo inside XR; no old arm in {len(empty)}: Xo == O there)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("vlm", "regions", "smoke", "freeze-settings", "generate", "panels", "score",
              "self-test", "repanel"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--vlm-repo", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--repo", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--image")
    ap.add_argument("--mask")
    ap.add_argument("--prompt")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--repo-base", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--lora", default=None, help="LoRA dir for --followup map_lora")
    ap.add_argument("--case", default=None, help="case id for --repanel (E1y)")
    ap.add_argument("--followup", choices=("greyref", "map", "map_base", "map_lora", "e1b", "wide",
                                                       "outline", "greymap", "e1m", "map_gated", "e1d", "map_lora_r", "e1r",
                                                       "e1y_stick", "e1y_constr", "e1y",
                                                       "e1k_open", "e1k_old", "e1k_r", "e1k"),
                    help="E1g greyref / E1b-zero map / E1b arms map_base (B), map_lora (C) / e1b "
                         "sitting / E1m arms outline (O), greymap (G) / e1m sitting")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.vlm:
        run_vlm(a)
    elif a.regions:
        make_regions(a)
    elif a.smoke:
        if not (a.image and a.mask and a.prompt):
            ap.error("--smoke needs --image, --mask, --prompt")
        smoke(a)
    elif a.freeze_settings:
        freeze_settings(a)
    elif a.generate:
        generate(a)
    elif a.repanel:
        repanel_e1y(a)
    elif a.panels:
        {"e1b": panels_e1b, "wide": panels_wide, "e1m": panels_e1m, "e1d": panels_e1d, "e1r": panels_e1r,
         "e1y": panels_e1y, "e1k": panels_e1k}.get(a.followup, panels_followup)(a) if a.followup else panels(a)
    elif a.score:
        {"e1b": score_e1b, "wide": score_wide, "e1m": score_e1m, "e1d": score_e1d, "e1r": score_e1r,
         "e1y": score_e1y, "e1k": score_e1k}.get(a.followup, score_followup)(a) if a.followup else score(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
