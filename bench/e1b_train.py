"""E1b trained — map-conditioned LoRA on rendered pairs (MODERN_BASE_EVAL.md, "E1b trained";
rules fixed there before any training data). Three steps, all on the GPU machine:

    # 1. cache: crops, VAE latents, prompt embeddings (text encoder + VAE only)
    python bench/e1b_train.py --cache F:/regionflow-data/datasets/e1b_v2d \
        --cache-dir F:/regionflow-data/cache/e1b_v2d --repo black-forest-labs/FLUX.2-klein-base-4B
    python bench/e1b_train.py --cache F:/regionflow-data/datasets/e1b_v2d_val \
        --cache-dir F:/regionflow-data/cache/e1b_v2d_val --repo black-forest-labs/FLUX.2-klein-base-4B
    # 2. train (transformer + LoRA only; frozen settings below)
    python bench/e1b_train.py --train --cache-dir F:/regionflow-data/cache/e1b_v2d \
        --repo black-forest-labs/FLUX.2-klein-base-4B --out F:/regionflow-data/lora/e1b
    # 3. sanity check on 8 validation pairs (the rule: map colours in >= 4/8, or R left
    #    unchanged in >= 4/8 -> training failed, a bug to fix, not an E1b result)
    python bench/e1b_train.py --sample F:/regionflow-data/datasets/e1b_v2d_val \
        --repo black-forest-labs/FLUX.2-klein-base-4B --lora F:/regionflow-data/lora/e1b \
        --out F:/regionflow-data/lora/e1b/val_sheet.png

What the model sees — the same as `Flux2KleinInpaintPipeline` at test time (diffusers 0.43.0
source): noisy target latents (time-coordinate 0) followed by reference tokens [source, map]
(time-coordinates 10, 20 from `_prepare_image_ids`); prompt embeddings from the Qwen3 encoder
(layers 9, 18, 27, padded to 512). Loss and noise follow diffusers'
`train_dreambooth_lora_flux2_klein_img2img.py`: x_t = (1 − σ)·x0 + σ·ε, target ε − x0,
timestep = t / 1000, uniform timestep sampling over the scheduler's grid; here the squared
error is weighted ×3 on tokens inside R. LoRA on the reference script's default modules
(to_q / to_k / to_v / to_out.0 of the double-stream blocks; to_qkv_mlp_proj and attn.to_out of
the single-stream blocks).

Frozen (pre-registration, amended 2026-12-03 before any caching): klein-base-4B, rank 16,
alpha 16, 3,000 optimiser steps, effective batch 4 (batch 1 × 4 accumulation, crops differ in
size), AdamW lr 1e-4, bf16 weights / fp32 LoRA, gradient checkpointing, final checkpoint only.
Crops: R's share of the crop drawn log-uniformly in [3%, 25%] per sample (the 30 test windows
have R at 3-14%, median 6%; bbox(R) + 25% gave ~20%), resized to the test's model area 1024².
Prompts: the generator template + the E1b-zero map sentence (the test prompt's structure).
24 GB fallback (fixed): `--area 589824` (768²), then `--rank 8 --area 262144` (512²).

Smoke before the full run: `--cache ... --limit 5`, `--train ... --steps 5`, `--sample ... --n 2`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

STEPS, RANK, LR, ACCUM, AREA, R_WEIGHT, MARGIN = 3000, 16, 1e-4, 4, 1024 * 1024, 3.0, 0.25
# R's share of the crop: drawn log-uniformly per sample so training covers the test windows.
# Measured 2026-12-03: bbox(R) + 25% gives R ~20% of the crop (median, v2d gate); the 30 test
# windows give R 6% (median; 10-90%: 3-14%). Same model area as the test (MODEL_AREA, 1024²).
SHARE_LO, SHARE_HI, SHARE_TEST_MEDIAN = 0.03, 0.25, 0.06
SEED = 20261203
TEST_STEPS, TEST_GUIDANCE = 28, 4.0          # base-4B inference settings (pre-registered)


# ------------------------------------------------------------------ pure helpers ---
def crop_box(R: np.ndarray, margin=MARGIN):
    """bbox(R) + margin of its size per side, clamped to the image."""
    H, W = R.shape
    ys, xs = np.nonzero(R)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    mx, my = int(round(margin * (x1 - x0))), int(round(margin * (y1 - y0)))
    return (max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my))


def share_crop(R: np.ndarray, share: float, rng: random.Random):
    """A crop in which R covers about `share` of the area: bbox(R) grown about its centre by
    sqrt(area(R) / (share * area(bbox))) (never smaller than bbox(R) + a 2% margin), moved by up to
    a quarter of the free room each way so R is not always centred, clamped to the image."""
    H, W = R.shape
    ys, xs = np.nonzero(R)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    k = max(1.04, math.sqrt(R.sum() / (share * bw * bh)))
    cw, ch = min(W, int(round(bw * k))), min(H, int(round(bh * k)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    jx = rng.uniform(-0.25, 0.25) * max(0, cw - bw)
    jy = rng.uniform(-0.25, 0.25) * max(0, ch - bh)
    left = int(round(min(max(cx + jx - cw / 2, 0), W - cw)))
    top = int(round(min(max(cy + jy - ch / 2, 0), H - ch)))
    left, top = min(left, x0), min(top, y0)                       # keep all of R inside
    left, top = max(left, x1 - cw), max(top, y1 - ch)
    return (left, top, left + cw, top + ch)


def draw_share(rng: random.Random):
    return math.exp(rng.uniform(math.log(SHARE_LO), math.log(SHARE_HI)))


def model_hw(w, h, area=AREA):
    """Size the model runs at: same aspect, ~area pixels, multiples of 16 (2x2 patches of the
    8x VAE); the same rule as flux2_klein_model.model_size."""
    s = math.sqrt(area / (w * h))
    snap = lambda v: max(16, int(round(v * s / 16)) * 16)   # noqa: E731
    return snap(w), snap(h)


def token_weights(R_crop: np.ndarray, hw, r_weight=R_WEIGHT):
    """Per-token loss weight on the packed latent grid (H/16 x W/16): r_weight where any pixel
    of the token's 16x16 patch lies in R, else 1."""
    from PIL import Image  # noqa: PLC0415
    w, h = hw
    m = np.asarray(Image.fromarray(R_crop.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
    g = m.reshape(h // 16, 16, w // 16, 16).any(axis=(1, 3))
    return np.where(g, r_weight, 1.0).astype(np.float32)


def prompt_key(p: str) -> str:
    return hashlib.sha256(p.encode()).hexdigest()[:16]


def flow_inputs(x0, noise, sigma):
    """Rectified-flow noising and the velocity target (diffusers' Flux2 training scripts)."""
    return (1.0 - sigma) * x0 + sigma * noise, noise - x0


def weighted_mse(pred, target, w_tokens):
    """pred/target (1, N, C) packed tokens; w_tokens (N,)."""
    err = ((pred.float() - target.float()) ** 2).mean(-1)           # (1, N)
    return (err * w_tokens[None]).sum() / w_tokens.sum()


# ------------------------------------------------------------------ cache ---
def to_tensor(img):
    import torch  # noqa: PLC0415
    a = np.asarray(img.convert("RGB"), np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)[None]


def load_pipe(repo, with_transformer, device="cuda", offload=False):
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinPipeline  # noqa: PLC0415
    kw = {} if with_transformer else {"transformer": None}
    pipe = Flux2KleinPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16, **kw)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def cache(args):
    """Crops (bbox(R) + 25%), VAE latents of target / source / map, token weights, and one
    prompt embedding file per distinct prompt."""
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    d, out = Path(args.cache), Path(args.cache_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(exist_ok=True)
    recs = [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r.get("ok")][: args.limit or None]
    from e1_inpaint import MAP_SUFFIX  # noqa: PLC0415  (the test-time prompt structure)
    pipe = load_pipe(args.repo, with_transformer=False, offload=args.offload)
    index = []
    for i, r in enumerate(recs):
        s = d / r["id"]
        dst = out / "samples" / f"{r['id']}.pt"
        prompt = (s / "prompt.txt").read_text().strip() + MAP_SUFFIX
        pk = prompt_key(prompt)
        index.append({"id": r["id"], "prompt_key": pk, "object": r["object"]})
        if not (out / "prompts" / f"{pk}.pt").exists():
            with torch.no_grad():
                emb, _ = pipe.encode_prompt(prompt=prompt, device=pipe._execution_device)
            torch.save({"prompt": prompt, "emb": emb[0].to(torch.bfloat16).cpu()},
                       out / "prompts" / f"{pk}.pt")
        if dst.exists():
            continue
        R = np.asarray(Image.open(s / "R.png").convert("L")) > 127
        crng = random.Random(f"{SEED}-{r['id']}")       # per-sample, reproducible
        box = share_crop(R, draw_share(crng), crng)
        cw, ch = box[2] - box[0], box[3] - box[1]
        w, h = model_hw(cw, ch, args.area)
        ims = {k: Image.open(s / f"{k}.png").convert("RGB").crop(box) for k in ("source", "map", "target")}
        lat = {}
        with torch.no_grad():
            for k, im in ims.items():
                im = im.resize((w, h), Image.NEAREST if k == "map" else Image.BICUBIC)
                x = to_tensor(im).to(pipe.vae.device, torch.bfloat16)
                lat[k] = pipe._encode_vae_image(x, generator=None)[0].to(torch.bfloat16).cpu()
        torch.save({"target": lat["target"], "source": lat["source"], "map": lat["map"],
                    "w_tokens": torch.from_numpy(token_weights(R[box[1]:box[3], box[0]:box[2]], (w, h), R_WEIGHT)).flatten(),
                    "prompt_key": pk, "box": list(map(int, box)), "hw": [w, h],
                    "R_share": float(R[box[1]:box[3], box[0]:box[2]].mean())}, dst)
        if i % 50 == 0:
            print(f"  cached {i + 1}/{len(recs)}  {r['id']}  {w}x{h}")
    (out / "index.json").write_text(json.dumps({"source": str(d), "area": args.area,
                                                "n": len(index), "samples": index}, indent=1))
    print(f"{len(index)} samples -> {out}")


# ------------------------------------------------------------------ train ---
LORA_TARGETS_DOUBLE = ["to_k", "to_q", "to_v", "to_out.0"]


def lora_targets(n_single):
    return LORA_TARGETS_DOUBLE + ["to_qkv_mlp_proj"] + \
        [f"single_transformer_blocks.{i}.attn.to_out" for i in range(n_single)]


def build_inputs(sample, prompt_emb, sigma, noise):
    """One training example -> transformer kwargs + target + token weights, using the
    pipeline's own static helpers (the inference path)."""
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinInpaintPipeline as P  # noqa: PLC0415  (the test-time pipeline)
    x0 = sample["target"][None]                     # (1, 128, h, w), patchified + normalised
    src, mp = sample["source"][None], sample["map"][None]
    xt, target = flow_inputs(x0, noise, sigma)
    lat_ids = P._prepare_latent_ids(xt)
    cond_ids = P._prepare_image_ids([src, mp], 1)
    hidden = torch.cat([P._pack_latents(xt), P._pack_latents(src), P._pack_latents(mp)], dim=1)
    ids = torch.cat([lat_ids, cond_ids], dim=1)
    emb = prompt_emb[None]
    txt_ids = P._prepare_text_ids(emb)
    n_target = lat_ids.shape[1]
    return ({"hidden_states": hidden, "encoder_hidden_states": emb, "img_ids": ids,
             "txt_ids": txt_ids, "guidance": None},
            P._pack_latents(target), n_target)


def train(args):
    import torch  # noqa: PLC0415
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline  # noqa: PLC0415
    from diffusers import Flux2Transformer2DModel  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model_state_dict  # noqa: PLC0415
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    cd, out = Path(args.cache_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((cd / "index.json").read_text())["samples"]
    dev = args.device
    tr = args.transformer or Flux2Transformer2DModel.from_pretrained(
        args.repo, subfolder="transformer", torch_dtype=torch.bfloat16)
    tr.requires_grad_(False)
    tr.to(dev)
    if args.grad_ckpt:
        tr.enable_gradient_checkpointing()
    gated = bool(getattr(args, "map_lora", False))      # E1d (MODERN_BASE_EVAL "E1d"): arm D
    t2i = bool(getattr(args, "t2i", False))             # E1r stage 1: the render-look adapter
    adapter = getattr(args, "adapter", None)            # E1r stage 2: arm E, trained with that adapter frozen
    if gated + t2i + bool(adapter) > 1:
        raise SystemExit("--map-lora, --t2i and --adapter are separate runs; give at most one")
    import render_adapter as ra  # noqa: PLC0415
    from map_lora import MARKER, SPEC, apply, write_marker  # noqa: PLC0415
    kind = "map-lora" if gated else "t2i" if t2i else "adapter" if adapter else "plain"
    found = ("map-lora" if (out / MARKER).exists() else "t2i" if ra.is_adapter(out)
             else "adapter" if ra.is_e1r(out) else "plain")
    if found != kind and any(out.glob("ckpt_*")):
        raise SystemExit(f"{out}: existing checkpoints come from a {found} run, this is a {kind} run; use a new --out")
    adapter_sha = None
    if adapter:          # loading builds and inits the adapter's layers: keep the torch RNG where C's run has it, so
        cpu_rng = torch.get_rng_state()     # the edit LoRA's init and every noise draw match C's (one change only)
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        adapter_sha = ra.load_frozen(tr, adapter)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    tr.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
                              target_modules=lora_targets(tr.config.num_single_layers)))
    if adapter:
        tr.set_adapters([ra.ADAPTER_NAME, ra.EDIT_NAME])
        n_frozen = ra.freeze_adapter(tr)
        print(f"E1r: render-look adapter {adapter} (sha {adapter_sha}) loaded frozen ({n_frozen} tensors) and active; "
              f"only the edit LoRA trains and is saved")

    def mark(d):                                        # the run's kind travels with every saved LoRA
        if gated:
            write_marker(d)
        elif t2i:
            ra.write_adapter_marker(d, {"steps": args.steps, "rank": args.rank})
        elif adapter:
            ra.write_e1r_marker(d, adapter, adapter_sha)
    if gated:
        map_info = apply(tr)
        print(f"E1d gated map LoRA: {map_info['gate']}; attention {map_info['attn']}")
    mark(out)                                           # before any checkpoint, so --resume finds the run's kind
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()                       # fp32 LoRA weights, bf16 base
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = args.scheduler or FlowMatchEulerDiscreteScheduler.from_pretrained(args.repo, subfolder="scheduler")
    sig_grid, t_grid = sched.sigmas, sched.timesteps
    n_train = sched.config.num_train_timesteps
    prompts = {}
    log = (out / "train_log.jsonl").open("a")
    meta = {"repo": args.repo, "rank": args.rank, "lr": args.lr, "steps": args.steps,
            "accum": args.accum, "r_weight": R_WEIGHT, "seed": SEED, "n_samples": len(index),
            "lora_targets": "double: to_q/k/v/out.0; single: to_qkv_mlp_proj, attn.to_out",
            "map_lora": dict(SPEC, **{k: v for k, v in map_info.items()}) if gated else None,
            "t2i_adapter": t2i, "adapter": str(adapter) if adapter else None, "adapter_sha": adapter_sha}
    (out / "train_config.json").write_text(json.dumps(meta, indent=1))
    first = torch.load(cd / "prompts" / f"{index[0]['prompt_key']}.pt")["emb"]
    if first.shape[-1] != tr.config.joint_attention_dim:
        raise SystemExit(f"prompt embedding width {first.shape[-1]} != transformer "
                         f"joint_attention_dim {tr.config.joint_attention_dim}: wrong text encoder?")
    t0 = time.time()
    window = []                                    # step losses since the last log line
    gwin = []                                      # pre-clip gradient norms since the last log line
    start = 0
    if getattr(args, "resume", False):
        ck = sorted(out.glob("ckpt_*"), key=lambda p: int(p.name.split("_")[1]))
        if not ck:
            raise SystemExit(f"--resume: no ckpt_* in {out}")
        state = torch.load(ck[-1] / "train_state.pt", weights_only=False)
        sd = Flux2KleinPipeline.lora_state_dict(str(ck[-1]))
        sd = sd[0] if isinstance(sd, tuple) else sd
        sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
        from peft import set_peft_model_state_dict  # noqa: PLC0415
        set_peft_model_state_dict(tr, sd)
        for p in params:
            p.data = p.data.float()
        opt.load_state_dict(state["opt"])
        rng.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        start = state["step"] + 1
        print(f"resumed from {ck[-1]} at step {start}")
    tr.train()
    for step in range(start, args.steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(args.accum):
            item = rng.choice(index)
            s = torch.load(cd / "samples" / f"{item['id']}.pt")
            if item["prompt_key"] not in prompts:
                prompts[item["prompt_key"]] = torch.load(cd / "prompts" / f"{item['prompt_key']}.pt")["emb"]
            k = rng.randrange(n_train)                 # uniform over the scheduler grid
            sigma = float(sig_grid[k])
            timestep = torch.tensor([float(t_grid[k])], device=dev)
            noise = torch.randn_like(s["target"][None].float()).to(torch.bfloat16)
            if t2i:                                    # stage 1: the target crop alone, every token weighted 1
                kw, target, n_t, w_tok = ra.t2i_inputs(s, prompts[item["prompt_key"]], sigma, noise)
            else:
                kw, target, n_t = build_inputs(s, prompts[item["prompt_key"]], sigma, noise)
                w_tok = s["w_tokens"]
            kw = {key: (v.to(dev, torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                        else v.to(dev) if torch.is_tensor(v) else v) for key, v in kw.items()}
            kw["img_ids"], kw["txt_ids"] = kw["img_ids"].long(), kw["txt_ids"].long()
            with torch.autocast(device_type="cuda" if "cuda" in dev else "cpu", dtype=torch.bfloat16):
                pred = tr(timestep=timestep / 1000, return_dict=False, **kw)[0][:, :n_t]
            loss = weighted_mse(pred, target.to(dev), w_tok.to(dev)) / args.accum
            loss.backward()
            tot += float(loss.detach())
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))   # pre-clip norm (diagnostic only)
        opt.step()
        if step == 0:
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(f"step 0: {kw['hidden_states'].shape[1]} image tokens, peak GPU {mem:.1f} GB")
            log.write(json.dumps({"step": 0, "image_tokens": kw["hidden_states"].shape[1],
                                  "peak_gpu_gb": round(mem, 2)}) + "\n")
        window.append(tot)
        gwin.append(gnorm)
        if step % 10 == 0 or step == args.steps - 1:
            # "loss" = this step; "loss_mean" = mean over the steps since the last line (the
            # per-step loss swings with the random noise level σ; the mean is what to plot)
            # diagnostics (do not change training): gradient norm before clipping, share of steps clipped,
            # LoRA weight norm (A and B), GPU memory high-water mark
            with torch.no_grad():
                na = sum(float(p.float().pow(2).sum()) for n_, p in tr.named_parameters() if "lora_A" in n_) ** .5
                nb = sum(float(p.float().pow(2).sum()) for n_, p in tr.named_parameters() if "lora_B" in n_) ** .5
            log.write(json.dumps({"step": step, "loss": tot, "loss_mean": sum(window) / len(window),
                                  "n": len(window), "steps_total": args.steps,
                                  "sec": round(time.time() - t0, 1),
                                  "grad_norm_mean": round(sum(gwin) / len(gwin), 5),
                                  "grad_norm_max": round(max(gwin), 5),
                                  "clipped": sum(g > 1.0 for g in gwin), "lora_A_norm": round(na, 4),
                                  "lora_B_norm": round(nb, 4),
                                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                  if torch.cuda.is_available() else None}) + "\n")
            window, gwin = [], []
            log.flush()
            try:
                import train_log_html  # noqa: PLC0415
                train_log_html.write(out)                  # <out>/log.html, a live view (reloads every 30 s)
            except Exception as e:                         # a page problem must never stop a 25 h run
                print(f"log.html not written: {e}")
            print(f"step {step}/{args.steps} loss {tot:.4f} ({time.time() - t0:.0f}s)")
        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
            ck = out / f"ckpt_{step + 1}"
            Flux2KleinPipeline.save_lora_weights(ck, transformer_lora_layers=get_peft_model_state_dict(
                tr, adapter_name=ra.EDIT_NAME))
            mark(ck)
            torch.save({"step": step, "opt": opt.state_dict(), "py_rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state()}, ck / "train_state.pt")
            print(f"checkpoint -> {ck} (diagnostic / resume only; the test uses the final LoRA)")
    Flux2KleinPipeline.save_lora_weights(out, transformer_lora_layers=get_peft_model_state_dict(
        tr, adapter_name=ra.EDIT_NAME))           # the edit LoRA only, never the render adapter
    mark(out)
    print(f"LoRA -> {out} (final step only, as pre-registered)")
    return tr


# ------------------------------------------------------------------ sample (sanity) ---
def sample(args):
    """8 validation pairs through Flux2KleinInpaintPipeline (base-4B + LoRA, 28 steps,
    guidance 4.0, strength 1.0), with the same crop and the map as image_reference; sheet rows:
    source | map | output | target."""
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinInpaintPipeline  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    d = Path(args.sample)
    recs = [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines() if l.strip()]
    recs = random.Random(SEED).sample([r for r in recs if r.get("ok")], args.n)
    pipe = Flux2KleinInpaintPipeline.from_pretrained(args.repo, torch_dtype=torch.bfloat16)
    from map_lora import is_gated, load_gated  # noqa: PLC0415
    from render_adapter import refuse_adapter  # noqa: PLC0415
    refuse_adapter(args.lora, "--sample (the adapter's check is --adapter-sheet)")
    if is_gated(args.lora):                               # E1d: gate + mapiso mask, never the plain loader
        load_gated(pipe, args.lora)
    elif args.lora:
        pipe.load_lora_weights(args.lora)
    pipe.enable_model_cpu_offload() if args.offload else pipe.to(args.device)
    rows = []
    for r in recs:
        s = d / r["id"]
        R = np.asarray(Image.open(s / "R.png").convert("L")) > 127
        box = share_crop(R, SHARE_TEST_MEDIAN, random.Random(0))   # the test's typical scale
        cw, ch = box[2] - box[0], box[3] - box[1]
        w, h = model_hw(cw, ch, args.area)
        src = Image.open(s / "source.png").convert("RGB").crop(box)
        mp = Image.open(s / "map.png").convert("RGB").crop(box)
        tgt = Image.open(s / "target.png").convert("RGB").crop(box)
        msk = Image.fromarray(R[box[1]:box[3], box[0]:box[2]].astype(np.uint8) * 255)
        g = torch.Generator("cpu").manual_seed(0)
        from e1_inpaint import MAP_SUFFIX  # noqa: PLC0415
        out = pipe(prompt=(s / "prompt.txt").read_text().strip() + MAP_SUFFIX,
                   image=src.resize((w, h), Image.BICUBIC),
                   mask_image=msk.resize((w, h), Image.NEAREST),
                   image_reference=mp.resize((w, h), Image.NEAREST), height=h, width=w,
                   strength=1.0, num_inference_steps=TEST_STEPS, guidance_scale=TEST_GUIDANCE,
                   generator=g).images[0].resize((cw, ch), Image.BICUBIC)
        a = np.asarray(src).copy()
        m = np.asarray(msk) > 0
        a[m] = np.asarray(out)[m]
        tiles = [src, mp, Image.fromarray(a), tgt]
        hh = 256
        tiles = [t.resize((max(1, int(t.width * hh / t.height)), hh)) for t in tiles]
        row = Image.new("RGB", (sum(t.width for t in tiles) + 18, hh + 14), "white")
        ImageDraw.Draw(row).text((2, 1), f"{r['id']} {r['object']}  source | map | output | target",
                                 fill=(0, 0, 0))
        x = 0
        for t in tiles:
            row.paste(t, (x, 14))
            x += t.width + 6
        rows.append(row)
    W = max(r.width for r in rows)
    sheet = Image.new("RGB", (W, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(args.out)
    print(f"-> {args.out}. Rule: map colours visible in >= 4/8, or R left unchanged in >= 4/8 "
          f"-> training failed (a bug to fix, not an E1b result).")


# ------------------------------------------------------------------ self-test (CPU) ---
def self_test():
    """CPU: pure helpers, then a full training step + LoRA save / reload on a TINY random
    Flux2 transformer, built with the real diffusers 0.43 classes and helpers (the path that
    runs on the GPU, not a neighbouring one)."""
    import tempfile  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline  # noqa: PLC0415
    from diffusers import Flux2Transformer2DModel  # noqa: PLC0415
    R = np.zeros((100, 200), bool)
    R[40:60, 50:90] = True
    assert crop_box(R) == (40, 35, 100, 65)
    big = np.zeros((1000, 1000), bool)
    big[400:500, 450:520] = True
    for share in (0.03, 0.06, 0.25):
        b = share_crop(big, share, random.Random(1))
        got = big[b[1]:b[3], b[0]:b[2]].mean()
        assert abs(got - share) / share < 0.15, (share, got)
        assert big[b[1]:b[3], b[0]:b[2]].sum() == big.sum(), "R cut by the crop"
    shares = [draw_share(random.Random(i)) for i in range(2000)]
    assert SHARE_LO <= min(shares) and max(shares) <= SHARE_HI
    assert model_hw(300, 200, 768 * 768) == (944, 624) and model_hw(16, 16, 16 * 16) == (16, 16)
    tw = token_weights(np.pad(np.ones((16, 16), bool), ((0, 16), (0, 16))), (32, 32))
    assert tw.tolist() == [[3.0, 1.0], [1.0, 1.0]]
    x0, n = torch.zeros(1, 2, 2, 2), torch.ones(1, 2, 2, 2)
    xt, tgt = flow_inputs(x0, n, 0.25)
    assert torch.allclose(xt, torch.full_like(xt, 0.25)) and torch.allclose(tgt, n)
    p, t = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
    assert abs(float(weighted_mse(p, t, torch.tensor([3.0, 1.0]))) - 1.0) < 1e-6
    # tiny transformer: joint_attention_dim must equal the cached prompt embedding width
    tiny = Flux2Transformer2DModel(in_channels=128, num_layers=1, num_single_layers=2,
                                   attention_head_dim=32, num_attention_heads=2,
                                   joint_attention_dim=48, timestep_guidance_channels=32,
                                   axes_dims_rope=(8, 8, 8, 8), guidance_embeds=False)
    with tempfile.TemporaryDirectory() as td:
        cd = Path(td) / "cache"
        (cd / "samples").mkdir(parents=True)
        (cd / "prompts").mkdir()
        g = torch.Generator().manual_seed(0)
        h, w = 4, 6
        torch.save({"target": torch.randn(128, h, w, generator=g).bfloat16(),
                    "source": torch.randn(128, h, w, generator=g).bfloat16(),
                    "map": torch.randn(128, h, w, generator=g).bfloat16(),
                    "w_tokens": torch.ones(h * w), "prompt_key": "pk", "box": [0, 0, 1, 1],
                    "hw": [w * 16, h * 16]}, cd / "samples" / "s0.pt")
        torch.save({"prompt": "p", "emb": torch.randn(7, 48, generator=g).bfloat16()},
                   cd / "prompts" / "pk.pt")
        (cd / "index.json").write_text(json.dumps({"samples": [{"id": "s0", "prompt_key": "pk"}]}))
        s = torch.load(cd / "samples" / "s0.pt")
        kw, target, n_t = build_inputs(s, torch.load(cd / "prompts" / "pk.pt")["emb"], 0.5,
                                       torch.randn(1, 128, h, w).bfloat16())
        assert kw["hidden_states"].shape == (1, 3 * h * w, 128) and n_t == h * w
        ids = kw["img_ids"][0]
        assert ids[:n_t, 0].eq(0).all() and ids[n_t:2 * n_t, 0].eq(10).all() and ids[2 * n_t:, 0].eq(20).all()
        assert target.shape == (1, h * w, 128)
        args = argparse.Namespace(cache_dir=str(cd), out=str(Path(td) / "lora"), repo="(tiny)",
                                  steps=2, rank=4, lr=1e-3, accum=2, device="cpu",
                                  grad_ckpt=False, transformer=tiny, save_every=1, resume=False,
                                  scheduler=FlowMatchEulerDiscreteScheduler())
        before = {k: v.clone() for k, v in tiny.state_dict().items()}
        tr = train(args)
        lora = [k for k in tr.state_dict() if "lora_" in k]
        assert lora, "no LoRA parameters"
        base_same = all(torch.equal(before[k], v) for k, v in tr.state_dict().items() if k in before)
        assert base_same, "base weights changed"
        sd = Flux2KleinPipeline.lora_state_dict(str(Path(td) / "lora"))
        sd = sd[0] if isinstance(sd, tuple) else sd
        assert any("lora" in k for k in sd), "saved file has no LoRA keys"
        # reload through the test-time pipeline's loader into a fresh copy; output must change
        from diffusers import Flux2KleinInpaintPipeline  # noqa: PLC0415
        fresh = Flux2Transformer2DModel.from_config(tiny.config)
        fresh.load_state_dict({k: v for k, v in before.items()})
        kw2 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
               for k, v in kw.items()}
        kw2["img_ids"], kw2["txt_ids"] = kw2["img_ids"].long(), kw2["txt_ids"].long()
        fresh.eval()
        with torch.no_grad():
            y0 = fresh(timestep=torch.tensor([0.5]), return_dict=False, **kw2)[0]
        Flux2KleinInpaintPipeline.load_lora_into_transformer(sd, transformer=fresh)
        fresh.eval()
        with torch.no_grad():
            y1 = fresh(timestep=torch.tensor([0.5]), return_dict=False, **kw2)[0]
        assert any("lora" in n for n, _ in fresh.named_parameters()), "LoRA not loaded"
        assert not torch.allclose(y0, y1), "loaded LoRA does not change the output"
        # checkpoint + resume: ckpt_1 written; resuming to 2 steps from it reproduces the
        # uninterrupted run's final LoRA (same data order, noise and optimiser state)
        assert (Path(td) / "lora" / "ckpt_1" / "train_state.pt").exists()
        final_a = Flux2KleinPipeline.lora_state_dict(str(Path(td) / "lora"))
        final_a = final_a[0] if isinstance(final_a, tuple) else final_a
        tiny_b = Flux2Transformer2DModel.from_config(tiny.config)
        tiny_b.load_state_dict(before)
        args_b = argparse.Namespace(**{**vars(args), "transformer": tiny_b, "resume": True,
                                       "save_every": 0})
        train(args_b)
        final_b = Flux2KleinPipeline.lora_state_dict(str(Path(td) / "lora"))
        final_b = final_b[0] if isinstance(final_b, tuple) else final_b
        diff = max(float((final_a[k].float() - final_b[k].float()).abs().max()) for k in final_a)
        assert diff < 1e-5, f"resume does not reproduce the run (max diff {diff})"
        print(f"  checkpoint + resume reproduce the uninterrupted run (max diff {diff:.1e})")
        # E1d: the same tiny run with --map-lora: marker + config written, mask and gate active in the
        # trained model, base frozen, LoRA trained; a plain resume into that dir is refused
        tiny_d = Flux2Transformer2DModel.from_config(tiny.config)
        tiny_d.load_state_dict(before)
        out_d = Path(td) / "lora_d"
        args_d = argparse.Namespace(**{**vars(args), "transformer": tiny_d, "out": str(out_d), "map_lora": True,
                                       "save_every": 1, "resume": False})
        trd = train(args_d)
        from map_lora import MARKER  # noqa: PLC0415
        assert (out_d / MARKER).exists() and (out_d / "ckpt_1" / MARKER).exists()
        assert json.loads((out_d / "train_config.json").read_text())["map_lora"]["mask"] == "mapiso"
        assert type(trd.transformer_blocks[0].attn.processor).__name__ == "RoutedDouble"
        assert all(torch.equal(before[k], v) for k, v in trd.state_dict().items() if k in before)
        lb = [v for k, v in trd.state_dict().items() if "lora_B" in k]
        assert any(float(v.abs().max()) > 0 for v in lb), "gated LoRA did not train"
        trd.eval()
        kw3 = dict(kw2)
        with torch.no_grad():
            ya = trd(timestep=torch.tensor([0.5]), return_dict=False, **kw3)[0]
            kw3["encoder_hidden_states"] = kw3["encoder_hidden_states"] + 3 * torch.randn_like(
                kw3["encoder_hidden_states"])
            yb = trd(timestep=torch.tensor([0.5]), return_dict=False, **kw3)[0]
        nt = kw3["hidden_states"].shape[1] // 3
        assert torch.allclose(ya[:, 2 * nt:], yb[:, 2 * nt:], atol=1e-5), "text reached the map tokens"
        assert not torch.allclose(ya[:, :nt], yb[:, :nt], atol=1e-4), "text no longer reaches the output"
        offs = []
        hk = [m.register_forward_hook(lambda m, a, o: offs.append(float(
            (o - m.base_layer(a[0])).abs().amax(-1)[0][:-nt].max()))) for m in trd.modules()
            if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
        with torch.no_grad():
            trd(timestep=torch.tensor([0.5]), return_dict=False, **kw2)
        for h in hk:
            h.remove()
        assert offs and max(offs) == 0.0, f"trained gated LoRA touches non-map tokens ({max(offs)})"
        try:
            tiny_e = Flux2Transformer2DModel.from_config(tiny.config)
            tiny_e.load_state_dict(before)
            train(argparse.Namespace(**{**vars(args_d), "transformer": tiny_e, "map_lora": False}))
            raise AssertionError("plain training into a gated dir with checkpoints was not refused")
        except SystemExit:
            pass
        print(f"  E1d --map-lora: {len(offs)} gated layers, delta 0 off the map, text blocked from the map")
        # E1r: stage 1 (--t2i) trains a render-look adapter on the target crop alone; stage 2 (--adapter) is
        # arm C's run with it loaded frozen and active; only the edit LoRA trains and is saved
        import render_adapter as ra  # noqa: PLC0415
        h, w = 4, 6                                           # (h was reused as a hook handle above)
        kt, tt, nt1, wt = ra.t2i_inputs(s, torch.load(cd / "prompts" / "pk.pt")["emb"], 0.5,
                                        torch.randn(1, 128, h, w).bfloat16())
        assert kt["hidden_states"].shape == (1, h * w, 128) and nt1 == h * w and wt.tolist() == [1.0] * (h * w)
        assert kt["img_ids"][0, :, 0].eq(0).all(), "t2i tokens must sit at time-coordinate 0"
        tiny_t = Flux2Transformer2DModel.from_config(tiny.config)
        tiny_t.load_state_dict(before)
        out_t = Path(td) / "adapter"
        train(argparse.Namespace(**{**vars(args), "transformer": tiny_t, "out": str(out_t), "t2i": True,
                                    "save_every": 1, "resume": False}))
        assert ra.is_adapter(out_t) and ra.is_adapter(out_t / "ckpt_1") and not ra.is_e1r(out_t)
        sd_t = Flux2KleinPipeline.lora_state_dict(str(out_t))
        sd_t = sd_t[0] if isinstance(sd_t, tuple) else sd_t
        assert len(sd_t) == len(sd) and any(float(v.abs().max()) > 0 for k, v in sd_t.items() if "lora_B" in k)
        tiny_e = Flux2Transformer2DModel.from_config(tiny.config)
        tiny_e.load_state_dict(before)
        out_e = Path(td) / "lora_e"
        tre = train(argparse.Namespace(**{**vars(args), "transformer": tiny_e, "out": str(out_e),
                                          "adapter": str(out_t), "save_every": 1, "resume": False}))
        rp = {k: v for k, v in tre.named_parameters() if f".{ra.ADAPTER_NAME}." in k}
        assert rp and not any(v.requires_grad for v in rp.values()), "render adapter is trainable"
        loaded = {k.removeprefix("transformer."): v for k, v in sd_t.items()}
        for k, v in rp.items():                               # still exactly the stage-1 weights
            k0 = k.replace(f".{ra.ADAPTER_NAME}.", ".")
            assert k0 in loaded and torch.allclose(v.float(), loaded[k0].float()), f"adapter moved: {k}"
        assert set(tre.active_adapters()) == {ra.ADAPTER_NAME, ra.EDIT_NAME}, tre.active_adapters()
        sd_e = Flux2KleinPipeline.lora_state_dict(str(out_e))
        sd_e = sd_e[0] if isinstance(sd_e, tuple) else sd_e
        assert len(sd_e) == len(sd) and not any(ra.ADAPTER_NAME in k for k in sd_e), "adapter keys saved"
        diff_e = max(float((sd_e[k].float() - sd_t[k].float()).abs().max()) for k in sd_e)
        assert diff_e > 0, "saved the adapter instead of the edit LoRA"
        mk = json.loads((out_e / ra.E1R_MARKER).read_text())
        assert mk["adapter_sha"] == ra.weights_sha(out_t) and ra.is_e1r(out_e / "ckpt_1")
        tre.eval()
        with torch.no_grad():
            y_both = tre(timestep=torch.tensor([0.5]), return_dict=False, **kw2)[0]
            tre.set_adapters([ra.EDIT_NAME])
            y_edit = tre(timestep=torch.tensor([0.5]), return_dict=False, **kw2)[0]
        assert not torch.allclose(y_both, y_edit), "the adapter does not change the training forward"
        for bad in ({"t2i": True, "adapter": str(out_t)}, {"map_lora": True, "adapter": str(out_t)}):
            try:
                train(argparse.Namespace(**{**vars(args), "transformer": tiny_d, "out": str(Path(td) / "x"), **bad}))
                raise AssertionError(f"mixed run {bad} not refused")
            except SystemExit:
                pass
        try:                                                  # plain run into the E1r dir (has ckpts)
            train(argparse.Namespace(**{**vars(args), "transformer": tiny_d, "out": str(out_e), "save_every": 0}))
            raise AssertionError("plain run into an E1r dir not refused")
        except SystemExit:
            pass
        for fn in (lambda: ra.refuse_adapter(out_t, "x"), lambda: ra.load_frozen(tiny_d, out_e)):
            try:
                fn()
                raise AssertionError("adapter guard did not refuse")
            except SystemExit:
                pass
        ra.refuse_adapter(out_e, "x")                          # an edit LoRA passes
        key = [{"row": i, "tile1": "adapter" if i % 2 else "base", "tile2": "base" if i % 2 else "adapter"}
               for i in range(8)]
        lab = [{"row": i, "closer": "tile1" if i % 2 else "tile2"} for i in range(8)]   # adapter every row
        assert ra.adapter_reading(lab, key) == (8, ra.adapter_reading(lab, key)[1])
        lab[0]["closer"] = "tile1"
        assert ra.adapter_reading(lab, key)[0] == 7 and ra.adapter_reading(lab, key)[1].startswith("ADAPTER OK")
        lab[1]["closer"] = "tile2"
        assert ra.adapter_reading(lab, key)[0] == 6 and ra.adapter_reading(lab, key)[1].startswith("ADAPTER FAILED")
        from e1_inpaint import sign_p  # noqa: PLC0415
        assert sign_p(7, 1) <= 0.05 < sign_p(6, 2)
        # one change only: an adapter with B = 0 must leave the edit LoRA exactly as a plain run's (same init,
        # same noise, same samples), so E vs C differs by the adapter's weights and nothing else
        out_z = Path(td) / "adapter_zero"
        Flux2KleinPipeline.save_lora_weights(out_z, transformer_lora_layers={
            k.removeprefix("transformer."): (torch.zeros_like(v) if "lora_B" in k else v) for k, v in sd_t.items()})
        (out_z / "train_config.json").write_text((out_t / "train_config.json").read_text())
        ra.write_adapter_marker(out_z, {"steps": 0, "rank": 4})
        tiny_z = Flux2Transformer2DModel.from_config(tiny.config)
        tiny_z.load_state_dict(before)
        out_ez = Path(td) / "lora_ez"
        train(argparse.Namespace(**{**vars(args), "transformer": tiny_z, "out": str(out_ez),
                                    "adapter": str(out_z), "save_every": 0, "resume": False}))
        sd_z = Flux2KleinPipeline.lora_state_dict(str(out_ez))
        sd_z = sd_z[0] if isinstance(sd_z, tuple) else sd_z
        dz = max(float((sd_z[k].float() - final_a[k].float()).abs().max()) for k in final_a)
        assert set(sd_z) == set(final_a) and dz == 0.0, f"a zero adapter changes the edit run (max diff {dz})"
        # resume of an E1r stage-2 run from its checkpoint reproduces the uninterrupted one
        tiny_r = Flux2Transformer2DModel.from_config(tiny.config)
        tiny_r.load_state_dict(before)
        train(argparse.Namespace(**{**vars(args), "transformer": tiny_r, "out": str(out_e),
                                    "adapter": str(out_t), "save_every": 0, "resume": True}))
        sd_er = Flux2KleinPipeline.lora_state_dict(str(out_e))
        sd_er = sd_er[0] if isinstance(sd_er, tuple) else sd_er
        dr = max(float((sd_er[k].float() - sd_e[k].float()).abs().max()) for k in sd_e)
        assert dr < 1e-5, f"E1r resume does not reproduce the run (max diff {dr})"
        tiny_r2 = Flux2Transformer2DModel.from_config(tiny.config)       # and a stage-1 resume is accepted
        tiny_r2.load_state_dict(before)
        train(argparse.Namespace(**{**vars(args), "transformer": tiny_r2, "out": str(out_t), "t2i": True,
                                    "save_every": 0, "resume": True}))
        print(f"  E1r: a zero adapter leaves the edit run exact (diff {dz}); stage-2 resume diff {dr:.1e}")
        print(f"  E1r: t2i adapter trained ({len(sd_t)} keys); stage 2 keeps it frozen ({len(rp)} tensors), "
              f"saves only the edit LoRA, logs sha {mk['adapter_sha']}")
        print(f"  tiny train: {len(lora)} LoRA tensors, base frozen, saved {len(sd)} keys")
    print("SELF-TEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", metavar="DATASET_DIR")
    ap.add_argument("--cache-dir")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--sample", metavar="VAL_DATASET_DIR")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--out")
    ap.add_argument("--lora")
    ap.add_argument("--steps", type=int, default=None, help=f"default {STEPS}; with --t2i 1000")
    ap.add_argument("--rank", type=int, default=RANK)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--accum", type=int, default=ACCUM)
    ap.add_argument("--area", type=int, default=AREA)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="--cache: first N ok samples (smoke)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="--train: also save LoRA + optimiser state every N steps (ckpt_<step>/); "
                         "diagnostic / resume only, the test uses the final LoRA")
    ap.add_argument("--resume", action="store_true", help="--train: continue from the last ckpt_*")
    ap.add_argument("--map-lora", action="store_true",
                    help="--train: E1d arm D, LoRA delta on the map tokens only + mapiso attention mask")
    ap.add_argument("--t2i", action="store_true",
                    help="--train: E1r stage 1, the render-look adapter (target crops as text-to-image)")
    ap.add_argument("--adapter", help="--train: E1r stage 2 (arm E), arm C's run with this stage-1 adapter frozen")
    ap.add_argument("--adapter-sheet", metavar="VAL_DATASET_DIR",
                    help="E1r stage-1 check: base vs base + adapter (--lora), blind sheet -> --out")
    ap.add_argument("--adapter-score", metavar="SHEET_PNG", help="E1r stage-1 check: read the labelled ledger")
    ap.add_argument("--n", type=int, default=8, help="--sample: validation pairs")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    a = ap.parse_args()
    a.transformer = a.scheduler = None
    if a.steps is None:
        import render_adapter  # noqa: PLC0415
        a.steps = render_adapter.ADAPTER_STEPS if a.t2i else STEPS
    if a.self_test:
        self_test()
    elif a.cache:
        cache(a)
    elif a.train:
        train(a)
    elif a.sample:
        sample(a)
    elif a.adapter_sheet:
        import render_adapter  # noqa: PLC0415
        render_adapter.adapter_sheet(a)
    elif a.adapter_score:
        import render_adapter  # noqa: PLC0415
        render_adapter.adapter_score(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
