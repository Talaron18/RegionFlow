"""E1r: a throwaway render-look adapter (MODERN_BASE_EVAL "E1r"), after AnimateDiff's domain adapter
(Guo et al. 2023, §4.1: a LoRA trained on the video frames as plain images absorbs their look, the motion module
is trained with it loaded, and it is dropped at inference).

Stage 1 (`e1b_train.py --train --t2i`): a LoRA on E1b's target crops as plain text-to-image denoising (no source
or map tokens). Its dir carries ADAPTER_MARKER.
Stage 2 (`e1b_train.py --train --adapter <stage-1 dir>`): arm C's training with that LoRA loaded as a second,
frozen PEFT adapter ("render"); only the edit LoRA ("default") trains and is saved. Its dir carries E1R_MARKER
(the adapter's path and weight hash).
Test: the edit LoRA alone (`e1_inpaint.py --followup map_lora_r`); the adapter is never loaded.

Load guards: an adapter dir is not an edit LoRA (every edit loader refuses it); an E1r edit LoRA loads only
through --followup map_lora_r, and arm C's path refuses it.

CPU self-test: python bench/e1b_train.py --self-test (covers both stages on a tiny Flux2).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ADAPTER_MARKER = "render_adapter.json"
E1R_MARKER = "e1r.json"
ADAPTER_NAME, EDIT_NAME = "render", "default"
ADAPTER_STEPS = 1000                 # stage 1, effective batch 4 -> ~2 passes over the 2,042 target crops
WEIGHTS = "pytorch_lora_weights.safetensors"


def is_adapter(d) -> bool:
    return d is not None and (Path(d) / ADAPTER_MARKER).exists()


def is_e1r(d) -> bool:
    return d is not None and (Path(d) / E1R_MARKER).exists()


def weights_sha(d) -> str:
    return hashlib.sha256((Path(d) / WEIGHTS).read_bytes()).hexdigest()[:16]


def write_adapter_marker(out, meta):
    (Path(out) / ADAPTER_MARKER).write_text(json.dumps(dict(meta, kind="E1r render-look adapter (stage 1)"),
                                                       indent=1))


def write_e1r_marker(out, adapter_dir, adapter_sha):
    (Path(out) / E1R_MARKER).write_text(json.dumps({"kind": "E1r edit LoRA (stage 2)",
                                                    "adapter": str(adapter_dir), "adapter_sha": adapter_sha},
                                                   indent=1))


def refuse_adapter(d, what):
    if is_adapter(d):
        raise SystemExit(f"{d} is the E1r render-look adapter, not an edit LoRA: {what} cannot load it")


def t2i_inputs(sample, prompt_emb, sigma, noise):
    """Stage 1: the target crop alone as a text-to-image example (no reference tokens)."""
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinInpaintPipeline as P  # noqa: PLC0415
    from e1b_train import flow_inputs  # noqa: PLC0415
    x0 = sample["target"][None]
    xt, target = flow_inputs(x0, noise, sigma)
    ids = P._prepare_latent_ids(xt)
    emb = prompt_emb[None]
    n = ids.shape[1]
    return ({"hidden_states": P._pack_latents(xt), "encoder_hidden_states": emb, "img_ids": ids,
             "txt_ids": P._prepare_text_ids(emb), "guidance": None}, P._pack_latents(target), n,
            torch.ones(n))


def load_frozen(transformer, adapter_dir):
    """Stage 2: the stage-1 LoRA as PEFT adapter "render", weights loaded, never trained."""
    from diffusers import Flux2KleinPipeline  # noqa: PLC0415
    from peft import LoraConfig, set_peft_model_state_dict  # noqa: PLC0415
    from e1b_train import lora_targets  # noqa: PLC0415
    if not is_adapter(adapter_dir):
        raise SystemExit(f"--adapter {adapter_dir}: no {ADAPTER_MARKER} (not a stage-1 render-look adapter)")
    cfg = json.loads((Path(adapter_dir) / "train_config.json").read_text())
    transformer.add_adapter(LoraConfig(r=cfg["rank"], lora_alpha=cfg["rank"], init_lora_weights="gaussian",
                                       target_modules=lora_targets(transformer.config.num_single_layers)),
                            adapter_name=ADAPTER_NAME)
    sd = Flux2KleinPipeline.lora_state_dict(str(adapter_dir))
    sd = sd[0] if isinstance(sd, tuple) else sd
    sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
    res = set_peft_model_state_dict(transformer, sd, adapter_name=ADAPTER_NAME)
    unexpected = getattr(res, "unexpected_keys", None) or []
    if unexpected:
        raise SystemExit(f"adapter keys not loaded: {unexpected[:3]}")
    return weights_sha(adapter_dir)


def freeze_adapter(transformer):
    """PEFT's set_adapter(s) turns requires_grad on for every active adapter: turn the render one off again."""
    n = 0
    for name, p in transformer.named_parameters():
        if f".{ADAPTER_NAME}." in name:
            p.requires_grad_(False)
            n += 1
    if not n:
        raise RuntimeError("no render-adapter parameters found")
    return n


# ------------------------------------------------------------------ stage-1 check (positive control) ---
def adapter_sheet(args):
    """Blind positive control: for 8 validation crops, the same prompt and seed through the base model alone and
    through base + adapter (text-to-image), in a per-row random order, beside the real target crop. Per row the
    rater writes which tile's look is closer to the target (the generator's figures, flat Blender shading):
    `closer`: tile1 / tile2 in <out>.ledger.json; the order is in <out>.key.json."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinPipeline  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    from e1_inpaint import MAP_SUFFIX  # noqa: PLC0415
    from e1b_train import SEED, SHARE_TEST_MEDIAN, TEST_GUIDANCE, TEST_STEPS, model_hw, share_crop  # noqa: PLC0415
    if not is_adapter(args.lora):
        raise SystemExit(f"--adapter-sheet needs --lora <stage-1 adapter dir> ({ADAPTER_MARKER})")
    d, out = Path(args.adapter_sheet), Path(args.out)
    recs = [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines() if l.strip()]
    recs = random.Random(SEED).sample([r for r in recs if r.get("ok")], args.n)
    pipe = Flux2KleinPipeline.from_pretrained(args.repo, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload() if args.offload else pipe.to(args.device)
    jobs = []
    for r in recs:
        s = d / r["id"]
        R = np.asarray(Image.open(s / "R.png").convert("L")) > 127
        box = share_crop(R, SHARE_TEST_MEDIAN, random.Random(0))
        cw, ch = box[2] - box[0], box[3] - box[1]
        jobs.append((r, s, box, model_hw(cw, ch, args.area), (s / "prompt.txt").read_text().strip() + MAP_SUFFIX))

    def run():
        ims = []
        for r, s, box, (w, h), prompt in jobs:
            g = torch.Generator("cpu").manual_seed(0)
            ims.append(pipe(prompt=prompt, height=h, width=w, num_inference_steps=TEST_STEPS,
                            guidance_scale=TEST_GUIDANCE, generator=g).images[0])
        return ims
    base = run()
    pipe.load_lora_weights(str(args.lora))
    adapted = run()
    order = random.Random(SEED + 1)
    rows, key, ledger = [], [], []
    for i, ((r, s, box, _, _), b, a) in enumerate(zip(jobs, base, adapted)):
        tgt = Image.open(s / "target.png").convert("RGB").crop(box)
        flip = order.random() < 0.5
        pair = (a, b) if flip else (b, a)
        key.append({"row": i, "id": r["id"], "tile1": "adapter" if flip else "base",
                    "tile2": "base" if flip else "adapter"})
        ledger.append({"row": i, "closer": None})
        hh = 256
        tiles = [t.resize((max(1, int(t.width * hh / t.height)), hh)) for t in (tgt, *pair)]
        row = Image.new("RGB", (sum(t.width for t in tiles) + 18, hh + 14), "white")
        ImageDraw.Draw(row).text((2, 1), f"row {i}: render target | tile1 | tile2", fill=(0, 0, 0))
        x = 0
        for t in tiles:
            row.paste(t, (x, 14))
            x += t.width + 6
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(out)
    Path(f"{out}.ledger.json").write_text(json.dumps(ledger, indent=1))
    Path(f"{out}.key.json").write_text(json.dumps({"adapter_sha": weights_sha(args.lora), "rows": key}, indent=1))
    print(f"-> {out}; per row write closer: tile1 / tile2 in {out}.ledger.json, then --adapter-score {out}. "
          f"Do not open {out}.key.json first.")


def adapter_reading(ledger, key, need=7):
    """E1r stage-1 rule (paired, amended 2026-12-13 before any stage-1 image): per row the rater picks the tile whose
    look is closer to the render target; ADAPTER OK = the adapter's tile picked in >= 7/8 rows (one-sided sign
    p = .035). A base that already looks rendered (the prompts end in "3D render") does not fail the control."""
    lab = {e["row"]: e for e in ledger}
    n = 0
    for k in key:
        v = lab[k["row"]].get("closer")
        if v not in ("tile1", "tile2"):
            raise SystemExit(f"row {k['row']}: `closer` must be tile1 / tile2, got {v!r}")
        n += k[v] == "adapter"
    ok = n >= need
    return n, ("ADAPTER OK: stage 2 may start" if ok else
               "ADAPTER FAILED: it does not carry the render look; stop (an adapter failure, not an E1r result)")


def adapter_score(args):
    p = args.adapter_score
    ledger = json.loads(Path(f"{p}.ledger.json").read_text())
    key = json.loads(Path(f"{p}.key.json").read_text())["rows"]
    n, reading = adapter_reading(ledger, key)
    print(f"adapter's tile closer to the render target in {n}/{len(key)} rows -> {reading}")
