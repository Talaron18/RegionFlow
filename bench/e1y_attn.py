"""E1y-attn: inside klein's inpaint, where do the new pixels read from: the prompt, the map, or both?

Three conditions per case, everything else as the E1y generation (bench/e1_inpaint.py `inpaint`, same crop
window, R_y, steps, guidance, seed, MODEL_AREA):
  prompt  recipe prompt only ("core"), no map, no MAP_SUFFIX.   tokens [text | out | src]
  map     the layout map, prompt = MAP_SUFFIX alone (default) or "" (--map-text empty); no instruction.
                                                                 tokens [text | out | src | map]
  both    recipe prompt + MAP_SUFFIX + map: the E1y setting.     tokens [text | out | src | map]

HOW IT RECORDS (the method of bench/klein_grounding_probe.py). diffusers 0.43.0 hands the final rotary-encoded
queries and keys of every attention call (double and single blocks) to transformer_flux2.dispatch_attention_fn.
The recorder wraps that function, returns the stock result unchanged, and on the side computes
softmax(q k^T / sqrt(d)) for the rows it needs, one head and one row-chunk at a time (never (H, S, S)).
The self-test checks bit-identity of the model output and the recorded numbers against a brute-force softmax.

TEXT IS PADDED TO 512 and the transformer gets no text mask, so pad tokens take attention mass. Text mass is
split into instruction / MAP_SUFFIX / chat template / pad; "mass to the prompt" means the first two.

CFG. At guidance 4 the pipeline makes two transformer calls per step, cond first then uncond (prompt ""),
both padded to 512. Calls are tagged by order and checked against the cond embeddings. Word maps come from
cond calls only; the group masses are kept for both.

What is recorded per call (mean over heads), accumulated per (pass, double|single block, step third):
  mass[g, i]   share of out-token i's attention on group g in GROUPS
  word[w, i]   share of out-token i's attention on the tokens of word w (object noun, hand/arm word)
  nb3_src[i]   share on the 3x3 source tokens around i's own cell (positive control: locality)
  nb3_map[i]   the same on the map tokens
  read_map[j]  over out tokens inside R: mean attention on map token j (which map cells the new pixels read)
  read_src[j]  the same on source tokens
  wq_map[w, j] word w's tokens as queries: attention on map token j; wq_out[w, j] on out token j
PRIMARY STATISTIC (MODERN_BASE_EVAL "E1y-attn", fixed before any run): out tokens inside R, cond pass,
averaged over heads, all blocks and all steps: mass on prompt (instruction [+ suffix]) vs mass on map.
Per-block / per-step curves are exploratory.

    python bench/e1y_attn.py --self-test                       # CPU, tiny random transformer
    python bench/e1y_attn.py --run                             # GPU: base-4B, 4 default cases, constr maps
    python bench/e1y_attn.py --run --lora <dir>/e1d            # gated (arm D): safe now (not in the E1y sitting)
    python bench/e1y_attn.py --run --lora <dir>/e1r            # E1r (arm E): safe now
    python bench/e1y_attn.py --run --lora <dir>/e1b            # arm C: AFTER the E1y blind sitting and review only
    python bench/e1y_attn.py --run --e3 [--lora <dir>]           # E3 render scenes, oracle map -> runs/e1/attn/<model>_render
    python bench/e1y_attn.py --render runs/e1/attn/base_constr # panels + summary (CPU)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

GROUPS = ("instr", "suffix", "template", "pad", "out", "src", "map")
CONDS = ("prompt", "map", "both")
DEFAULT_CASES = ("T-alps4-flag", "T-byern-trophy", "T-kon1-tea", "T-rambrandt1-lantern")
# --e3 (2026-12-19): the E3 render scenes, oracle map and R (runs/e3/scenes/<id>/{source,map_O,R_O}.png), prompt =
# the scene's e1b_prompt (+ MAP_SUFFIX), as bench/e3_editor.py arms O / OL / OB / OD / OR. Default: 4 scenes where the
# old arm moves out from under grey (book, ball, bottle, candle).
E3_DEFAULT_CASES = ("e3_003", "e3_017", "e3_016", "e3_027")
NOUN = {"umbrella": "umbrella", "wineglass": "glass", "flag": "flag", "mug": "mug", "guitar": "guitar",
        "trophy": "trophy", "ball": "football", "scroll": "diploma", "balloon": "balloon", "bouquet": "bouquet",
        "mic": "microphone", "helmet": "helmet", "amfootball": "football", "teacup": "teacup",
        "branch": "branch", "icecream": "cone", "camera_front": "camera", "basket": "basket",
        "candle": "candle", "lantern": "lantern", "book": "book"}
LIMB_WORDS = ("hand", "hands", "arm", "arms")
OUT_ROOT = Path("runs/e1/attn")
# 0.40.0 vs 0.43.0 (diffed 2026-12-16): transformer_flux2.py differs only in type hints; the klein inpaint
# pipeline only in device handling (get_module_execution_device). Call order, layout, padding: identical.
DIFFUSERS_READ = ("0.40.0", "0.43.0")
T_PAD = 512
PATCH = 16


# ------------------------------------------------------------------ pure helpers ---
def neighbours3(gh, gw):
    """(n, 9) token indices of the 3x3 cell block around each cell, -1 off-grid."""
    idx = np.full((gh * gw, 9), -1, dtype=np.int64)
    for y in range(gh):
        for x in range(gw):
            k = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < gh and 0 <= xx < gw:
                        idx[y * gw + x, k] = yy * gw + xx
                    k += 1
    return idx


def word_tokens(text, phrase_start, phrase, word, offsets):
    """Token indices overlapping the first whole-word `word` inside `phrase`, which starts at phrase_start
    in the templated `text`."""
    m = re.search(rf"\b{re.escape(word)}\b", phrase)
    if not m:
        return []
    a, b = phrase_start + m.start(), phrase_start + m.end()
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]


def span_tokens(text, phrase, offsets):
    """(start char, token indices) of `phrase`'s LAST occurrence in `text`; ([], -1) if absent or empty."""
    if not phrase:
        return -1, []
    a = text.rfind(phrase)
    if a < 0:
        raise ValueError(f"phrase not found in the templated prompt: {phrase[:40]!r}")
    b = a + len(phrase)
    return a, [i for i, (s, e) in enumerate(offsets) if e > s and s >= a and e <= b]


# ---------------------------------------------------------------------- recorder ---
class Recorder:
    """Wraps transformer_flux2.dispatch_attention_fn; see the module docstring."""

    def __init__(self, chunk=1024):
        self.orig = self.module = None
        self.active = False
        self.chunk = chunk
        self.lay = None

    def install(self):
        from diffusers.models.transformers import transformer_flux2 as mod  # noqa: PLC0415
        if self.orig is not None:
            return
        self.module, self.orig = mod, mod.dispatch_attention_fn
        rec = self

        def wrapped(query, key, value, *args, **kwargs):
            out = rec.orig(query, key, value, *args, **kwargs)
            if rec.active:
                rec._record(query, key)
            return out
        mod.dispatch_attention_fn = wrapped

    def remove(self):
        if self.orig is not None:
            self.module.dispatch_attention_fn = self.orig
            self.orig = None

    def hook_passes(self, transformer, cfg, n_double):
        """Pre-forward hook on the transformer: count calls, tag cond / uncond by order (cond first)."""
        import torch  # noqa: PLC0415
        self.cfg, self.n_double = cfg, n_double
        self.fwd, self.cond_emb = -1, None

        def pre(module, args, kwargs):
            if not self.active:
                return
            self.fwd += 1
            self.block = 0
            ehs = kwargs.get("encoder_hidden_states")
            uncond = cfg and self.fwd % 2 == 1
            if self.fwd == 0:
                self.cond_emb = ehs.detach().clone()
            elif not uncond and not torch.equal(ehs, self.cond_emb):
                raise RuntimeError("E1y-attn: a call tagged cond does not carry the cond text embeddings")
            elif uncond and torch.equal(ehs, self.cond_emb) and not self.lay["empty_prompt"]:
                raise RuntimeError("E1y-attn: a call tagged uncond carries the cond text embeddings")
            self.tag = "uncond" if uncond else "cond"
            self.step = self.fwd // 2 if cfg else self.fwd
        return transformer.register_forward_pre_hook(pre, with_kwargs=True)

    def configure(self, T, n, k, gh, gw, text_groups, words, in_r, steps):
        """text_groups: name -> token indices (instr, suffix, template, pad); words: name -> token indices;
        in_r: (n,) bool, out cells inside R."""
        if gh * gw != n:
            raise ValueError("grid does not match n")
        self.lay = dict(T=T, n=n, k=k, gh=gh, gw=gw, text_groups=text_groups, words=words,
                        in_r=np.asarray(in_r, bool), steps=steps,
                        empty_prompt=not text_groups["instr"] and not text_groups["suffix"])
        self.nb = neighbours3(gh, gw)
        self.acc, self.log = {}, []
        self.fwd = -1

    def _bin(self):
        third = min(2, 3 * self.step // max(1, self.lay["steps"]))
        btype = "double" if self.block < self.n_double else "single"
        return f"{self.tag}|{btype}|{third}"

    def _record(self, query, key):
        import torch  # noqa: PLC0415
        L = self.lay
        T, n, k = L["T"], L["n"], L["k"]
        S = query.shape[1]
        if S != T + k * n:
            raise RuntimeError(f"E1y-attn: attention call has {S} tokens, expected {T}+{k}*{n}; layout wrong")
        stats = self.stats(query, key)
        b = self._bin()
        a = self.acc.setdefault(b, {kk: np.zeros_like(v) for kk, v in stats.items()} | {"calls": 0})
        for kk, v in stats.items():
            a[kk] += v
        a["calls"] += 1
        ir = L["in_r"]
        self.log.append({"fwd": self.fwd, "step": self.step, "block": self.block, "tag": self.tag,
                         "mass_R": stats["mass"][:, ir].mean(1).tolist(),
                         "nb3_src_R": float(stats["nb3_src"][ir].mean()),
                         "nb3_map_R": float(stats["nb3_map"][ir].mean()) if k == 3 else None})
        self.block += 1

    def stats(self, query, key):
        """Per-call statistics, mean over heads, float64 numpy. query/key: (B, S, H, D); batch element 0."""
        import torch  # noqa: PLC0415
        L = self.lay
        T, n, k = L["T"], L["n"], L["k"]
        o0, s0, m0 = T, T + n, T + 2 * n
        H, D = query.shape[2], query.shape[3]
        dev = query.device
        tg = {g: torch.as_tensor(ix, dtype=torch.long, device=dev) for g, ix in L["text_groups"].items()}
        wd = {w: torch.as_tensor(ix, dtype=torch.long, device=dev) for w, ix in L["words"].items()}
        nb = torch.as_tensor(self.nb, device=dev)
        nbv = (nb >= 0)
        nbc = nb.clamp(min=0)
        in_r = torch.as_tensor(L["in_r"], device=dev)
        nr = max(1, int(in_r.sum()))
        mass = torch.zeros(len(GROUPS), n, dtype=torch.float64, device=dev)
        word = torch.zeros(len(wd), n, dtype=torch.float64, device=dev)
        nb3_src = torch.zeros(n, dtype=torch.float64, device=dev)
        nb3_map = torch.zeros(n, dtype=torch.float64, device=dev)
        read_map = torch.zeros(n, dtype=torch.float64, device=dev)
        read_src = torch.zeros(n, dtype=torch.float64, device=dev)
        wq_map = torch.zeros(len(wd), n, dtype=torch.float64, device=dev)
        wq_out = torch.zeros(len(wd), n, dtype=torch.float64, device=dev)
        scale = 1.0 / math.sqrt(D)
        for h in range(H):
            kh = key[0, :, h].float()                                    # (S, D)
            for c0 in range(0, n, self.chunk):
                c1 = min(n, c0 + self.chunk)
                A = torch.softmax(query[0, o0 + c0:o0 + c1, h].float() @ kh.T * scale, dim=-1)   # (c, S)
                for gi, g in enumerate(GROUPS[:4]):
                    if len(tg[g]):
                        mass[gi, c0:c1] += A[:, tg[g]].sum(1).double()
                mass[4, c0:c1] += A[:, o0:s0].sum(1).double()
                mass[5, c0:c1] += A[:, s0:m0].sum(1).double()
                if k == 3:
                    mass[6, c0:c1] += A[:, m0:].sum(1).double()
                for wi, w in enumerate(wd):
                    if len(wd[w]):
                        word[wi, c0:c1] += A[:, wd[w]].sum(1).double()
                sub_nb, sub_v = nbc[c0:c1], nbv[c0:c1]
                src = A[:, s0:m0]
                nb3_src[c0:c1] += (torch.gather(src, 1, sub_nb) * sub_v).sum(1).double()
                r = in_r[c0:c1]
                read_src += src[r].sum(0).double() / nr
                if k == 3:
                    mp = A[:, m0:]
                    nb3_map[c0:c1] += (torch.gather(mp, 1, sub_nb) * sub_v).sum(1).double()
                    read_map += mp[r].sum(0).double() / nr
            for wi, w in enumerate(wd):                                  # word tokens as queries
                if len(wd[w]):
                    Aw = torch.softmax(query[0, wd[w], h].float() @ kh.T * scale, dim=-1).mean(0)   # (S,)
                    wq_out[wi] += Aw[o0:s0].double()
                    if k == 3:
                        wq_map[wi] += Aw[m0:].double()
        out = dict(mass=mass, word=word, nb3_src=nb3_src, nb3_map=nb3_map, read_map=read_map,
                   read_src=read_src, wq_map=wq_map, wq_out=wq_out)
        return {kk: (v / H).cpu().numpy() for kk, v in out.items()}


# ------------------------------------------------------------------------- run ---
def tokenize(pipe, prompt):
    tok = pipe.tokenizer
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, padding="max_length", truncation=True, max_length=T_PAD, return_offsets_mapping=True)
    return text, enc["offset_mapping"], enc["attention_mask"]


def text_layout(pipe, core, suffix, nouns):
    """Groups of text token indices and word token indices for the prompt core + suffix."""
    prompt = (core + suffix) if core else suffix.strip()
    text, offs, am = tokenize(pipe, prompt)
    a_core, instr = span_tokens(text, core, offs) if core else (-1, [])
    _, suf = span_tokens(text, suffix.strip(), offs) if suffix else (-1, [])
    pad = [i for i, m in enumerate(am) if m == 0]
    used = set(instr) | set(suf) | set(pad)
    template = [i for i in range(T_PAD) if i not in used]
    words = {}
    if core:
        for name, cands in nouns.items():
            for w in cands:
                ix = word_tokens(text, a_core, core, w, offs)
                if ix:
                    words[name] = ix
                    break
            else:
                raise SystemExit(f"E1y-attn: none of {cands} found in the prompt {core[:60]!r}")
    return prompt, {"instr": instr, "suffix": suf, "template": template, "pad": pad}, words


def lora_kind(lora):
    """base / e1b (arm C) / e1d (gated, arm D) / e1r (arm E), from the markers generation checks."""
    if not lora:
        return "base"
    import render_adapter as ra  # noqa: PLC0415
    from map_lora import is_gated  # noqa: PLC0415
    ra.refuse_adapter(lora, "e1y_attn")
    if is_gated(lora):
        return "e1d"
    if ra.is_e1r(lora):
        return "e1r"
    return "e1b"


def run(args):
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    import e1_inpaint as E  # noqa: PLC0415
    from e1y_maps import construction_layers  # noqa: F401,PLC0415  (import check: e1y_inputs needs it)
    from flux2_klein_model import model_size  # noqa: PLC0415
    from klein_grounding_probe import pool_mask  # noqa: PLC0415
    import diffusers  # noqa: PLC0415
    if diffusers.__version__ not in DIFFUSERS_READ:
        raise SystemExit(f"E1y-attn was read against diffusers {DIFFUSERS_READ}; this is {diffusers.__version__}")
    if args.e3:
        ids = args.cases or list(E3_DEFAULT_CASES)
        get_inputs = e3_inputs(ids)
    else:
        ids = args.cases or list(DEFAULT_CASES)
        get_inputs = photo_inputs(args.map)
    kind = lora_kind(args.lora)
    tag = kind + "_" + ("render" if args.e3 else args.map) + ("_maptextempty" if args.map_text == "empty" else "")
    root = Path(args.out or OUT_ROOT / tag)
    root.mkdir(parents=True, exist_ok=True)
    pipe = E.load_pipe(args.repo_base, args.offload)
    gate_info = None
    if kind == "e1d":                         # as e1_inpaint --followup map_gated: gate + mapiso routing. The
        from map_lora import load_gated  # noqa: PLC0415     routing only limits what MAP rows read; out and
        gate_info = load_gated(pipe, args.lora)              # text rows (all that is recorded) read every key
    elif args.lora:                           # e1b (arm C) and e1r (arm E): plain LoRA load, as generation does
        pipe.load_lora_weights(args.lora)
    cfg = E1B_G > 1 and not getattr(pipe.config, "is_distilled", False)
    rec = Recorder()
    rec.install()
    hook = rec.hook_passes(pipe.transformer, cfg, len(pipe.transformer.transformer_blocks))
    # the gated LoRA (E1d) acts on map tokens only and its hook requires [out | src | map]: with no map it IS
    # the base model, so `prompt` is skipped for it (base_*/ has that row)
    conds = tuple(c_ for c_ in CONDS if not (kind == "e1d" and c_ == "prompt"))
    meta = {"lora": args.lora, "kind": kind, "gate": gate_info, "map": "e3_oracle" if args.e3 else args.map, "map_text": args.map_text, "steps": E1B_S, "guidance": E1B_G,
            "seed": E.SEED, "cfg": cfg, "diffusers": diffusers.__version__, "cases": ids, "conds": list(conds)}
    (root / "meta.json").write_text(json.dumps(meta, indent=1))
    try:
        for cid in ids:
            src, R, win, ref, core, nouns = get_inputs(cid)
            x0, y0, x1, y1 = win
            w, h = model_size(x1 - x0, y1 - y0, area=E.MODEL_AREA)
            gh, gw = h // PATCH, w // PATCH
            in_r = pool_mask(R[y0:y1, x0:x1], gh, gw).reshape(-1) >= 0.5
            d = root / cid
            d.mkdir(exist_ok=True)
            Image.fromarray(src[y0:y1, x0:x1]).save(d / "source.png")
            Image.fromarray(ref[y0:y1, x0:x1]).save(d / "map.png")
            Image.fromarray((R[y0:y1, x0:x1] * 255).astype(np.uint8)).save(d / "R.png")
            for cond in conds:
                if (d / f"{cond}.npz").exists():
                    continue
                suffix = "" if cond == "prompt" else (E.MAP_SUFFIX if args.map_text == "suffix" else "")
                use_core = core if cond != "map" else ""
                prompt, tg, words = text_layout(pipe, use_core, suffix, nouns if use_core else {})
                k = 2 if cond == "prompt" else 3
                rec.configure(T_PAD, gh * gw, k, gh, gw, tg, words, in_r, E1B_S)
                rec.active = True
                try:
                    with torch.no_grad():
                        img = E.inpaint(pipe, src, R, win, prompt, E1B_S, E1B_G,
                                        ref_map=None if cond == "prompt" else ref)
                finally:
                    rec.active = False
                n_calls = sum(a["calls"] for a in rec.acc.values())
                want = (2 if cfg else 1) * E1B_S * (len(pipe.transformer.transformer_blocks)
                                                     + len(pipe.transformer.single_transformer_blocks))
                if n_calls != want:
                    raise SystemExit(f"E1y-attn: recorded {n_calls} attention calls, expected {want}")
                Image.fromarray(img[y0:y1, x0:x1]).save(d / f"{cond}_out.png")
                flat = {}
                for b, a in rec.acc.items():
                    for kk, v in a.items():
                        flat[f"{b}|{kk}"] = np.asarray(v, dtype=np.float32 if kk != "calls" else np.int64)
                np.savez_compressed(d / f"{cond}.npz", grid=np.array([gh, gw]), in_r=in_r,
                                    words=np.array(list(words)), **flat)
                (d / f"{cond}.json").write_text(json.dumps({"prompt": prompt, "words": {kk: len(v) for kk, v in
                                                            words.items()}, "log": rec.log}))
                ctl = control(rec.acc, in_r, gh * gw)
                print(f"  {cid} {cond}: {n_calls} calls; locality control out->src 3x3 = "
                      f"{ctl['nb3_src']:.3f} (uniform {ctl['uniform']:.4f}); prompt {ctl['prompt']:.3f} "
                      f"map {ctl['map']:.3f} (cond, R rows)")
    finally:
        hook.remove()
        rec.remove()
    print(f"-> {root}; render: python bench/e1y_attn.py --render {root}")


def photo_inputs(map_kind):
    """The 30 photo cases (E1y construction / stick maps): src, R, window, map, prompt core, nouns per case id."""
    from PIL import Image  # noqa: PLC0415
    import e1_inpaint as E  # noqa: PLC0415
    specs = json.loads(Path("bench/e1y_specs.json").read_text())
    prompts = json.loads((E.OUT / "prompts.json").read_text())
    cases = {c["id"]: c for c in E.load_cases()}
    fu = "e1y_constr" if map_kind == "constr" else "e1y_stick"

    def get(cid):
        c = cases[cid]
        src = np.asarray(Image.open(c["image"]).convert("RGB"))
        R, win, lay = E.e1y_inputs(c, fu, src)
        return (src, R, win, E.layout_map(src, R, lay), prompts[cid]["core"],
                {"object": [NOUN[specs[cid]["obj"]["kind"]]], "limb": list(LIMB_WORDS)})
    return get


def e3_inputs(ids):
    """The E3 render scenes with the oracle map and R, exactly as bench/e3_editor.py's oracle arms read them."""
    from PIL import Image  # noqa: PLC0415
    import e1_inpaint as E  # noqa: PLC0415
    from e3_editor import load_cases as e3_cases  # noqa: PLC0415
    cases = {c["id"]: c for c in e3_cases()}
    miss = [i for i in ids if i not in cases]
    if miss:
        raise SystemExit(f"not E3 case ids: {miss}")

    def get(cid):
        c = cases[cid]
        d = Path(c["_dir"])
        src = np.asarray(Image.open(d / "source.png").convert("RGB"))
        R = np.asarray(Image.open(d / "R_O.png")) >= 128
        ref = np.asarray(Image.open(d / "map_O.png").convert("RGB"))
        return src, R, E.crop_window([R], R.shape), ref, c["e1b_prompt"], {"object": [c["object"]],
                                                                            "limb": list(LIMB_WORDS)}
    return get


E1B_S, E1B_G = 28, 4.0          # bench/e1_inpaint.py E1B_STEPS, E1B_GUIDANCE (checked in self-test)


def _sum_bins(acc, key, tag="cond"):
    tot, calls = None, 0
    for b, a in acc.items():
        if b.split("|")[0] != tag:
            continue
        tot = a[key].astype(np.float64) if tot is None else tot + a[key]
        calls += int(a["calls"])
    return None if tot is None else tot / max(1, calls)


def control(acc, in_r, n):
    mass = _sum_bins(acc, "mass")
    return {"nb3_src": float(_sum_bins(acc, "nb3_src")[in_r].mean()), "uniform": 9.0 / n,
            "prompt": float(mass[0:2, in_r].sum(0).mean()), "map": float(mass[6, in_r].mean())}


def load_npz(p):
    z = np.load(p)
    acc = {}
    for kk in z.files:
        if kk.count("|") != 3:
            continue
        tag, bt, third, name = kk.split("|")
        acc.setdefault(f"{tag}|{bt}|{third}", {})[name] = z[kk]
    return acc, tuple(z["grid"]), z["in_r"].astype(bool), [str(w) for w in z["words"]]


# ---------------------------------------------------------------------- render ---
_CMAP = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21],
                  [250, 193, 39], [252, 255, 164]], dtype=np.float64)       # inferno-like anchors


def colorize(a, vmax):
    t = np.clip(a / max(vmax, 1e-12), 0, 1) * (len(_CMAP) - 1)
    i = np.floor(t).astype(int).clip(0, len(_CMAP) - 2)
    f = (t - i)[..., None]
    return (_CMAP[i] * (1 - f) + _CMAP[i + 1] * f).astype(np.uint8)


def heat_tile(grid_vals, gh, gw, size, vmax, base=None, rmask=None):
    from PIL import Image  # noqa: PLC0415
    hm = Image.fromarray(colorize(grid_vals.reshape(gh, gw), vmax)).resize(size, Image.NEAREST)
    hm = np.asarray(hm).astype(np.float64)
    if base is not None:
        hm = 0.7 * hm + 0.3 * np.asarray(base.resize(size)).astype(np.float64)
    hm = hm.astype(np.uint8)
    if rmask is not None:
        from scipy import ndimage  # noqa: PLC0415
        m = np.asarray(rmask.resize(size, Image.NEAREST)) > 127
        edge = m & ~ndimage.binary_erosion(m, iterations=2)
        hm[edge] = (0, 255, 160)
    return Image.fromarray(hm)


COLS = (("input", "INPUT (map, or source)"), ("output", "OUTPUT"), ("prompt", "looks at: PROMPT words"),
        ("map", "looks at: MAP"), ("src", "looks at: SOURCE photo"), ("object", "looks at: OBJECT word"),
        ("read_map", "MAP cells the region reads"))


def render(root):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    root = Path(root)
    summary = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        runs = {c: load_npz(d / f"{c}.npz") for c in CONDS if (d / f"{c}.npz").exists()}
        if not runs:
            continue
        src, mp, R = (Image.open(d / f) for f in ("source.png", "map.png", "R.png"))
        tw = 220
        th = round(tw * src.size[1] / src.size[0])
        vals = {}
        for c, (acc, (gh, gw), in_r, words) in runs.items():
            mass = _sum_bins(acc, "mass")
            word = _sum_bins(acc, "word")
            v = {"prompt": mass[0] + mass[1], "map": mass[6], "src": mass[5],
                 "object": word[words.index("object")] if "object" in words else None,
                 "read_map": _sum_bins(acc, "read_map") if c != "prompt" else None}
            vals[c] = (v, gh, gw)
            summary.setdefault(c, []).append({
                "case": d.name, **{g: float(mass[i, in_r].mean()) for i, g in enumerate(GROUPS)},
                "nb3_src": float(_sum_bins(acc, "nb3_src")[in_r].mean()),
                "nb3_map": float(_sum_bins(acc, "nb3_map")[in_r].mean()) if c != "prompt" else None,
                "uniform": 9.0 / (gh * gw)})
        vmax = {}
        for key in ("prompt", "map", "src", "object", "read_map"):
            pool = [v[key] for v, _, _ in vals.values() if v[key] is not None]
            vmax[key] = float(np.percentile(np.concatenate(pool), 99)) if pool else 1.0
        panel = Image.new("RGB", (len(COLS) * (tw + 6) + 70, len(CONDS) * (th + 6) + 64), "white")
        dr = ImageDraw.Draw(panel)
        bar = colorize(np.linspace(0, 1, 200)[None].repeat(10, 0), 1.0)
        panel.paste(Image.fromarray(bar), (70, len(CONDS) * (th + 6) + 40))
        dr.text((276, len(CONDS) * (th + 6) + 38), "dark = little attention ... bright = a lot (one scale per column, "
                "shared by the 3 rows; top 1% saturates). Green line = repaint region R. See runs/e1/attn/README.md",
                fill="black")
        for j, (_, title) in enumerate(COLS):
            dr.text((70 + j * (tw + 6), 4), title, fill="black")
        for i, c in enumerate(CONDS):
            y = 22 + i * (th + 6)
            dr.text((4, y + th // 2), c, fill="black")
            if c not in vals:
                continue
            v, gh, gw = vals[c]
            tiles = [(mp if c != "prompt" else src).resize((tw, th)),
                     Image.open(d / f"{c}_out.png").resize((tw, th))]
            for key in ("prompt", "map", "src", "object"):
                tiles.append(heat_tile(v[key], gh, gw, (tw, th), vmax[key], src, R) if v[key] is not None
                             else Image.new("RGB", (tw, th), (235, 235, 235)))
            tiles.append(heat_tile(v["read_map"], gh, gw, (tw, th), vmax["read_map"], mp)
                         if v["read_map"] is not None else Image.new("RGB", (tw, th), (235, 235, 235)))
            for j, t in enumerate(tiles):
                panel.paste(t, (70 + j * (tw + 6), y))
        panel.save(root / f"panel_{d.name}.png")
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    print("R rows, cond pass, all blocks and steps; mean over cases (share of attention):")
    print("| cond | instr | suffix | template | pad | out | src | map | src 3x3 | map 3x3 | uniform 3x3 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CONDS:
        rows = summary.get(c, [])
        if not rows:
            continue
        f = lambda k: (np.mean([r[k] for r in rows]) if rows[0][k] is not None else float("nan"))  # noqa: E731
        print(f"| {c} | " + " | ".join(f"{f(k):.3f}" for k in (*GROUPS, "nb3_src", "nb3_map")) +
              f" | {f('uniform'):.4f} |")
    print(f"-> {root}/panel_*.png, summary.json")


# ------------------------------------------------------------------ compare page ---
HEAT_KEYS = ("prompt", "map", "src", "object", "read_map")
NUM_COLS = (("instr", "instr"), ("suffix", "suffix"), ("template", "template"), ("pad", "pad"), ("out", "out (self)"),
            ("src", "src"), ("map", "map"), ("nb3_src", "src 3x3"), ("nb3_map", "map 3x3"))


def _b64_jpeg(img, q=85):
    import base64  # noqa: PLC0415
    import io  # noqa: PLC0415
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _case_values(d, cond):
    """Heat values of one (run, case, condition): the same quantities `render` draws."""
    acc, (gh, gw), in_r, words = load_npz(d / f"{cond}.npz")
    mass = _sum_bins(acc, "mass")
    word = _sum_bins(acc, "word")
    v = {"prompt": mass[0] + mass[1], "map": mass[6], "src": mass[5],
         "object": word[words.index("object")] if "object" in words else None,
         "read_map": _sum_bins(acc, "read_map") if cond != "prompt" else None}
    return v, gh, gw


def compare(root, out=None, tile=200):
    """One HTML page: per case, every run dir under `root` x condition as a row; each heat column shares ONE
    colour scale (99th percentile pooled over all rows of that case), so experiments are directly comparable.
    Under each case: that case's numbers from every run's summary.json (R rows, cond pass)."""
    import html  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    root = Path(root)
    runs = [d for d in sorted(root.iterdir()) if (d / "meta.json").exists()]
    if not runs:
        raise SystemExit(f"no run dirs (with meta.json) under {root}")
    metas = {d.name: json.loads((d / "meta.json").read_text()) for d in runs}
    sums = {d.name: json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {} for d in runs}
    cases = sorted({c.name for d in runs for c in d.iterdir() if c.is_dir()})
    bar = _b64_jpeg(Image.fromarray(colorize(np.linspace(0, 1, 256)[None].repeat(12, 0), 1.0)))
    parts = []
    for case in cases:
        rows = []
        for d in runs:
            cd = d / case
            for cond in CONDS:
                if (cd / f"{cond}.npz").exists():
                    rows.append((d, cd, cond, *_case_values(cd, cond)))
        if not rows:
            continue
        vmax = {}
        for k in HEAT_KEYS:
            pool = [r[3][k] for r in rows if r[3][k] is not None]
            vmax[k] = float(np.percentile(np.concatenate(pool), 99)) if pool else 1.0
        src = Image.open(rows[0][1] / "source.png")
        th = round(tile * src.size[1] / src.size[0])
        trs = []
        for d, cd, cond, v, gh, gw in rows:
            s_img, R = Image.open(cd / "source.png"), Image.open(cd / "R.png")
            mp = Image.open(cd / "map.png") if (cd / "map.png").exists() else s_img
            cells = [(mp if cond != "prompt" else s_img).resize((tile, th)),
                     Image.open(cd / f"{cond}_out.png").resize((tile, th))]
            for k in ("prompt", "map", "src", "object"):
                cells.append(heat_tile(v[k], gh, gw, (tile, th), vmax[k], s_img, R) if v[k] is not None else None)
            cells.append(heat_tile(v["read_map"], gh, gw, (tile, th), vmax["read_map"], mp)
                         if v["read_map"] is not None else None)
            tds = "".join(f'<td><img src="{_b64_jpeg(c)}" width="{tile}" height="{th}"></td>' if c is not None
                          else f'<td class="na" style="width:{tile}px;height:{th}px">not recorded</td>' for c in cells)
            trs.append(f'<tr><th class="rl">{html.escape(d.name)}<br><span>{cond}</span></th>{tds}</tr>')
        head = "".join(f"<th>{html.escape(t)}</th>" for _, t in COLS)
        scale = " · ".join(f"{k}: {vmax[k]:.4g}" for k in HEAT_KEYS)
        # numbers table
        nrows = []
        for d in runs:
            for cond in CONDS:
                hit = [r for r in sums[d.name].get(cond, []) if r["case"] == case]
                if not hit:
                    continue
                r = hit[0]
                tds = "".join(f"<td>{'—' if r.get(k) is None else f'{r[k]:.3f}'}</td>" for k, _ in NUM_COLS)
                nrows.append(f"<tr><th class='rl'>{html.escape(d.name)}</th><td>{cond}</td>{tds}"
                             f"<td>{r['uniform']:.4f}</td></tr>")
        nhead = "".join(f"<th>{t}</th>" for _, t in NUM_COLS)
        parts.append(f"""<section><h2>{html.escape(case)}</h2>
<p class="scale">shared colour-scale tops (value that reaches yellow): {scale}</p>
<table class="heat"><tr><th></th>{head}</tr>{''.join(trs)}</table>
<h3>summary.json, this case (share of attention of R rows, cond pass)</h3>
<table class="num"><tr><th>run</th><th>cond</th>{nhead}<th>uniform 3x3</th></tr>{''.join(nrows)}</table></section>""")
    # mean over cases, per run
    mrows = []
    for d in runs:
        for cond in CONDS:
            rs = sums[d.name].get(cond, [])
            if not rs:
                continue
            f = lambda k: ("—" if rs[0].get(k) is None else f"{np.mean([r[k] for r in rs]):.3f}")  # noqa: E731
            mrows.append(f"<tr><th class='rl'>{html.escape(d.name)}</th><td>{cond}</td><td>{len(rs)}</td>"
                         + "".join(f"<td>{f(k)}</td>" for k, _ in NUM_COLS) + "</tr>")
    nhead = "".join(f"<th>{t}</th>" for _, t in NUM_COLS)
    meta_rows = "".join(f"<tr><th class='rl'>{html.escape(n)}</th><td>{html.escape(str(m.get('kind')))}</td>"
                        f"<td>{html.escape(str(m.get('map')))}</td><td>{html.escape(', '.join(m.get('conds', [])))}</td>"
                        f"<td>{html.escape(str(m.get('diffusers')))}</td></tr>" for n, m in metas.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>E1y attention: experiments compared</title>
<style>
body{{font:14px/1.4 system-ui,sans-serif;margin:24px;color:#1b1b1b;background:#fff}}
h1{{font-size:20px}} h2{{font-size:17px;margin-top:36px;border-top:1px solid #ddd;padding-top:16px}} h3{{font-size:14px}}
table{{border-collapse:collapse}} .heat td{{padding:2px}} .heat th{{font-weight:600;font-size:12px;padding:4px}}
th.rl{{text-align:left;font-size:12px;white-space:nowrap;padding-right:8px}} th.rl span{{font-weight:400;color:#555}}
td.na{{background:#eee;color:#888;font-size:11px;text-align:center}}
.num td,.num th{{border:1px solid #ddd;padding:3px 8px;font-variant-numeric:tabular-nums;text-align:right;font-size:12px}}
.scale{{color:#555;font-size:12px}} .bar img{{vertical-align:middle}}
</style></head><body>
<h1>E1y attention — the same case across experiments, on one colour scale</h1>
<p>Each case below has one row per experiment × condition. Within a case, every heat-map <b>column</b> uses one colour scale
shared by all its rows (top = 99th percentile pooled over those rows), so a brighter cell means more attention, whichever
experiment it is in. Scales differ between cases and between columns. Green line = repaint region R.
How to read the columns: runs/e1/attn/README.md.</p>
<p class="bar">dark = little attention <img src="{bar}" width="256" height="12"> bright = a lot (top 1% saturates)</p>
<h3>Runs</h3><table class="num"><tr><th>run</th><th>LoRA kind</th><th>map</th><th>conditions</th><th>diffusers</th></tr>{meta_rows}</table>
<h3>summary.json, mean over cases</h3>
<table class="num"><tr><th>run</th><th>cond</th><th>cases</th>{nhead}</tr>{''.join(mrows)}</table>
{''.join(parts)}
</body></html>"""
    out = Path(out) if out else root / "compare.html"
    out.write_text(page)
    print(f"{len(cases)} cases x {len(runs)} runs -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


# --------------------------------------------------------------------- self-test ---
def _brute(q, k, lay, nbr):
    """Full softmax for every head, then the same statistics, for comparison."""
    import torch  # noqa: PLC0415
    T, n, kk = lay["T"], lay["n"], lay["k"]
    o0, s0, m0 = T, T + n, T + 2 * n
    A = torch.softmax(torch.einsum("shd,thd->hst", q[0].double(), k[0].double()) / math.sqrt(q.shape[-1]), -1)
    A = A.mean(0)                                           # (S, S), mean over heads
    out = A[o0:s0]
    mass = [out[:, lay["text_groups"][g]].sum(1) if len(lay["text_groups"][g]) else torch.zeros(n, dtype=A.dtype)
            for g in GROUPS[:4]]
    mass += [out[:, o0:s0].sum(1), out[:, s0:m0].sum(1),
             out[:, m0:].sum(1) if kk == 3 else torch.zeros(n, dtype=A.dtype)]
    src = out[:, s0:m0]
    nb3 = torch.tensor([sum(float(src[i, j]) for j in nbr[i] if j >= 0) for i in range(n)])
    r = torch.as_tensor(lay["in_r"])
    rs = src[r].sum(0) / max(1, int(r.sum()))
    word = out[:, lay["words"]["object"]].sum(1)
    return torch.stack(mass).numpy(), nb3.numpy(), rs.numpy(), word.numpy()


def self_test():
    import torch  # noqa: PLC0415
    import e1_inpaint as E  # noqa: PLC0415
    assert (E.E1B_STEPS, E.E1B_GUIDANCE) == (E1B_S, E1B_G), "keep E1B_S / E1B_G in step with e1_inpaint"
    # 1. neighbours
    nb = neighbours3(2, 3)
    assert sorted(j for j in nb[0] if j >= 0) == [0, 1, 3, 4] and (nb[4] >= 0).sum() == 6
    # 2. recorder statistics vs brute force (chunk smaller than n, 3-image layout and 2-image layout)
    g = torch.Generator().manual_seed(0)
    for kk in (3, 2):
        gh, gw, T, H, D = 3, 4, 7, 3, 8
        n = gh * gw
        S = T + kk * n
        q = torch.randn(1, S, H, D, generator=g)
        k = torch.randn(1, S, H, D, generator=g)
        rec = Recorder(chunk=5)
        in_r = np.zeros(n, bool)
        in_r[[1, 2, 5, 6]] = True
        tg = {"instr": [1, 2], "suffix": [3] if kk == 3 else [], "template": [0, 4] if kk == 3 else [0, 3, 4],
              "pad": [5, 6]}
        rec.configure(T, n, kk, gh, gw, tg, {"object": [2]}, in_r, steps=4)
        st = rec.stats(q, k)
        bm, bnb, brs, bw = _brute(q, k, rec.lay, rec.nb)
        assert np.allclose(st["mass"], bm, atol=1e-5), "group mass"
        assert np.allclose(st["mass"].sum(0), 1, atol=1e-5), "groups must cover every key"
        assert np.allclose(st["word"][0], bw, atol=1e-5), "word"
        assert np.allclose(st["nb3_src"], bnb, atol=1e-5), "3x3 locality"
        assert np.allclose(st["read_src"], brs, atol=1e-5), "read_src"
    # 3. through a tiny real Flux2 transformer: stock output unchanged; call count; layout assert; pass tags
    from e3q_attn import _inputs, _run, _tiny  # noqa: PLC0415
    model = _tiny()
    x, txt, img_ids, txt_ids, n = _inputs(n_txt=5, hw=(3, 4))
    ref, _ = _run(model, x, txt, img_ids, txt_ids)
    rec = Recorder(chunk=4)
    rec.install()
    hook = rec.hook_passes(model, cfg=True, n_double=len(model.transformer_blocks))
    try:
        rec.configure(5, n, 3, 3, 4, {"instr": [1, 2], "suffix": [], "template": [0], "pad": [3, 4]},
                      {"object": [2]}, np.ones(n, bool), steps=1)
        rec.active = True
        got, _ = _run(model, x, txt, img_ids, txt_ids)                  # cond
        txt_u = torch.randn_like(txt)
        _run(model, x, txt_u, img_ids, txt_ids)                          # uncond
        rec.active = False
        assert torch.equal(got, ref), "recording changed the model output"
        calls = {b: a["calls"] for b, a in rec.acc.items()}
        nb_, ns_ = len(model.transformer_blocks), len(model.single_transformer_blocks)
        assert sum(v for b, v in calls.items() if b.startswith("cond|double")) == nb_, calls
        assert sum(v for b, v in calls.items() if b.startswith("cond|single")) == ns_, calls
        assert sum(v for b, v in calls.items() if b.startswith("uncond")) == nb_ + ns_, calls
        m = _sum_bins(rec.acc, "mass")
        assert np.allclose(m.sum(0), 1, atol=1e-4)
        # a mis-tagged cond call (different embeddings at an even call) must raise
        rec.active = True
        try:
            _run(model, x, txt_u, img_ids, txt_ids)
            raise AssertionError("cond tag check did not fire")
        except RuntimeError as e:
            assert "cond text embeddings" in str(e)
        rec.active = False
        # wrong layout must raise
        rec.configure(5, n, 2, 3, 4, {"instr": [], "suffix": [], "template": [0], "pad": []}, {},
                      np.ones(n, bool), steps=1)
        rec.active = True
        try:
            _run(model, x, txt, img_ids, txt_ids)
            raise AssertionError("layout check did not fire")
        except RuntimeError as e:
            assert "layout wrong" in str(e)
        rec.active = False
    finally:
        rec.active = False
        hook.remove()
        rec.remove()
    # 3b. on top of the E1d routing (mapiso, split kernel), as for a gated LoRA: output unchanged, and the
    #     out rows (unrestricted under mapiso) recorded exactly as brute force
    import e3q_attn  # noqa: PLC0415
    model = _tiny()
    e3q_attn.install(model, "mapiso", check_version=False)
    routed_ref, _ = _run(model, x, txt, img_ids, txt_ids)
    rec = Recorder(chunk=4)
    rec.install()
    seen = {}
    orig_stats = rec.stats

    def spy(q_, k_):
        seen.setdefault("qk", (q_.detach().clone(), k_.detach().clone()))
        return orig_stats(q_, k_)
    rec.stats = spy
    hook = rec.hook_passes(model, cfg=False, n_double=len(model.transformer_blocks))
    try:
        rec.configure(5, n, 3, 3, 4, {"instr": [1, 2], "suffix": [], "template": [0], "pad": [3, 4]},
                      {"object": [2]}, np.ones(n, bool), steps=1)
        rec.active = True
        got, _ = _run(model, x, txt, img_ids, txt_ids)
        rec.active = False
        assert torch.equal(got, routed_ref), "recording changed the routed (mapiso) output"
        q_, k_ = seen["qk"]
        bm, _, _, _ = _brute(q_, k_, rec.lay, rec.nb)
        assert np.allclose(orig_stats(q_, k_)["mass"], bm, atol=1e-5), "out rows under mapiso"
    finally:
        rec.active = False
        hook.remove()
        rec.remove()
        if e3q_attn._ORIG_DISPATCH is not None:                 # undo the split-kernel patch for later tests
            from diffusers.models.transformers import transformer_flux2 as tf  # noqa: PLC0415
            tf.dispatch_attention_fn = e3q_attn._ORIG_DISPATCH
            e3q_attn._ORIG_DISPATCH = None
    # 4. word / span helpers
    text = "<user>his hand holding a red flag</user>"
    offs = [(0, 6), (6, 9), (9, 14), (14, 22), (22, 24), (24, 28), (28, 33), (33, 40)]
    a, ix = span_tokens(text, "his hand holding a red flag", offs)
    assert a == 6 and ix == [1, 2, 3, 4, 5, 6]
    assert word_tokens(text, a, "his hand holding a red flag", "flag", offs) == [6]
    assert word_tokens(text, a, "his hand holding a red flag", "hand", offs) == [2]
    # 5. render on synthetic npz
    import tempfile  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "T-x"
        d.mkdir()
        for f in ("source.png", "map.png", "R.png"):
            Image.new("RGB" if f != "R.png" else "L", (64, 48), 128).save(d / f)
        for c in CONDS:
            Image.new("RGB", (64, 48)).save(d / f"{c}_out.png")
            flat = {}
            for b in ("cond|double|0", "cond|single|2"):
                flat[f"{b}|mass"] = np.full((7, 12), 1 / 7, np.float32)
                flat[f"{b}|word"] = np.full((1, 12), 0.1, np.float32)
                for kk_ in ("nb3_src", "nb3_map", "read_map", "read_src"):
                    flat[f"{b}|{kk_}"] = np.full(12, 0.1, np.float32)
                flat[f"{b}|calls"] = np.array(1)
            np.savez_compressed(d / f"{c}.npz", grid=np.array([3, 4]), in_r=np.ones(12, bool),
                                words=np.array(["object"]), **flat)
        render(td)
        assert (Path(td) / "panel_T-x.png").exists()
    # --e3 inputs: every E3 scene gives a non-empty R inside its window, a map the size of the source, and a
    # prompt holding the object and a limb word (text_layout needs both)
    if (Path("runs/e3") / "cases.json").exists():
        from e3_editor import load_cases as e3_cases  # noqa: PLC0415
        e3_ids = [c["id"] for c in e3_cases()]
        assert set(E3_DEFAULT_CASES) <= set(e3_ids)
        get = e3_inputs(e3_ids)
        for cid in e3_ids:
            src, R, (x0, y0, x1, y1), ref, core, nouns = get(cid)
            assert src.shape == ref.shape and R.shape == src.shape[:2] and R.any(), cid
            assert R[y0:y1, x0:x1].sum() == R.sum(), cid
            assert nouns["object"][0] in core and any(w in core for w in LIMB_WORDS), cid
        print(f"  --e3 inputs OK on {len(e3_ids)} scenes")
    print("e1y_attn self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--render")
    ap.add_argument("--compare", help="dir holding run dirs (e.g. runs/e1/attn): one HTML page, shared scales")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--e3", action="store_true", help="the E3 render scenes (oracle map); default 4 scenes")
    ap.add_argument("--map", choices=("constr", "stick"), default="constr")
    ap.add_argument("--map-text", choices=("suffix", "empty"), default="suffix",
                    help="prompt of the `map` condition: MAP_SUFFIX alone (default) or the empty string")
    ap.add_argument("--lora", default=None, help="E1b LoRA dir; only after the E1y blind sitting and review")
    ap.add_argument("--repo-base", default="black-forest-labs/FLUX.2-klein-base-4B")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.run:
        run(a)
    elif a.render:
        render(a.render)
    elif a.compare:
        compare(a.compare, a.out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
