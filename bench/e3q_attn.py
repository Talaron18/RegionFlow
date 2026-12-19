"""E3q: attention routing between the source and the map inside FLUX.2 Klein inpaint.

Read from diffusers 0.40.0 (2026-12-10; figure docs/figures/ref_token_marking.svg); 0.43.0 differs in
these files only in device handling and type hints, and the self-test passes on both:
- Flux2KleinInpaintPipeline feeds the transformer one image sequence [output | source | map]
  (ref_images = [image_latents_encoded] + [image_reference]); text tokens come first.
  All three images share the H/W grid; only RoPE T differs (0 / 10 / 20).
- The stock processors (Flux2AttnProcessor in the double blocks, Flux2ParallelSelfAttnProcessor
  in the single blocks) get no mask: every token reads every token.

This module swaps those processors for one that always passes a boolean mask (True = may read):
- "open": everything True. Same kernel as the cut arms, so F vs Q differs only in the cut.
- "cut":  source rows cannot read map keys and map rows cannot read source keys. Map content can
          still reach the source through two hops (source reads output / text, which read the map).
- "iso":  each reference reads only its own tokens (the KV processor's pattern, per reference);
          source tokens' states then never depend on the map at all.
E3q2 (MODERN_BASE_EVAL "E3q2", written after the E3q result, before any E3q2 image):
- "isotext" (arm QT): as iso, but each reference also reads the text. Q2's six blocked cells minus the two
          reference -> text cells. Map content still reaches the source in two hops through the text
          (text reads the map, the source reads the text), so this is not "no path".
- "refs"  (arm QE): the references read only the references (source and map read each other), not the
          text or the output. Q2's six blocked cells minus Q's two (source <-> map).
E3t (MODERN_BASE_EVAL "E3t", written 2026-12-11 after the post hoc paint-shape note, before any E3t image):
- "notext" (arm N): the references cannot read the text; everything else open (they read the output and
          each other). Q2's six blocked cells minus isotext's four, so notext + isotext = iso, disjoint.
          The text still reaches the references in two hops (the output reads the text, the references
          read the output), so this removes direct text access only.
E3o (MODERN_BASE_EVAL "E3o", written 2026-12-12 after the E3t result, before any E3o image):
- "srcout" (arm SX): the source cannot read the output; everything else open.
- "mapout" (arm MX): the map cannot read the output; everything else open.
          srcout + mapout + cut = isotext, pairwise disjoint: QT's cut split into its three parts.
E1d (MODERN_BASE_EVAL "E1d", written 2026-12-12, before any E1d training): a TRAINED mask, not zero-shot.
- "mapiso" (arm D): the map reads only the map (EasyControl eq. 8 for one condition: condition tokens do
          not query text or noise); every other row is open, so the output and the source still read the
          map. Used in training (bench/e1b_train.py --map-lora) and at test (bench/map_lora.py).
The mask is indexed from the END of the sequence ([... text | out | src | map]), with the
per-image token count n taken from the double-block image stream (3n tokens), so it is right for
any text length (cond and uncond passes).

CPU self-test (needs torch + diffusers==0.40.0):  python bench/e3q_attn.py --self-test
"""
from __future__ import annotations

import argparse
import sys

MODES = ("open", "cut", "iso", "isotext", "refs", "notext", "srcout", "mapout", "mapiso")
# blocked (query group, key group) cells per mode; groups t = text, o = output, s = source, m = map
BLOCKED = {
    "open": set(),
    "cut": {("s", "m"), ("m", "s")},
    "iso": {("s", "t"), ("s", "o"), ("s", "m"), ("m", "t"), ("m", "o"), ("m", "s")},
    "isotext": {("s", "o"), ("s", "m"), ("m", "o"), ("m", "s")},
    "refs": {("s", "t"), ("s", "o"), ("m", "t"), ("m", "o")},
    "notext": {("s", "t"), ("m", "t")},
    "srcout": {("s", "o")},
    "mapout": {("m", "o")},
    "mapiso": {("m", "t"), ("m", "o"), ("m", "s")},
}
DIFFUSERS_READ = ("0.40.0", "0.43.0")   # versions whose source this was checked against (layout and processors)


def stock_names():
    return {"Flux2AttnProcessor", "Flux2ParallelSelfAttnProcessor"}


def build_mask(L, n, mode, device=None):
    """(1, 1, L, L) bool; layout [text (L-3n) | out n | src n | map n]; True = query may read key."""
    import torch  # noqa: PLC0415
    if mode not in MODES:
        raise ValueError(mode)
    if n <= 0 or L <= 3 * n:
        raise ValueError(f"bad layout: L={L}, n={n}")
    m = torch.ones(L, L, dtype=torch.bool, device=device)
    o0, s0, m0 = L - 3 * n, L - 2 * n, L - n          # text = [0, o0), out = [o0, s0), source = [s0, m0), map = [m0, L)
    span = {"t": (0, o0), "o": (o0, s0), "s": (s0, m0), "m": (m0, L)}
    for q, k in BLOCKED[mode]:
        m[span[q][0]:span[q][1], span[k][0]:span[k][1]] = False
    return m[None, None]


class SplitMask:
    """Stands in for the boolean mask of mode "mapiso" when install(..., fast=True): the attention is computed as
    two unmasked calls (rows before the map read every key; map rows read only map keys), which is the same
    function as the masked call but keeps the flash kernel. diffusers' own Flux2 KV processor uses this split for
    its reference tokens (transformer_flux2.py, `attn_txt_img` / `attn_ref`)."""

    def __init__(self, n):
        self.n = n


_ORIG_DISPATCH = None


def _patch_dispatch():
    """Make transformer_flux2's dispatch_attention_fn understand SplitMask (any other mask: unchanged)."""
    global _ORIG_DISPATCH
    from diffusers.models.transformers import transformer_flux2 as tf  # noqa: PLC0415
    if _ORIG_DISPATCH is not None:
        return
    import torch  # noqa: PLC0415
    _ORIG_DISPATCH = orig = tf.dispatch_attention_fn

    def dispatch(query, key, value, attn_mask=None, **kw):
        if not isinstance(attn_mask, SplitMask):
            return orig(query, key, value, attn_mask=attn_mask, **kw)
        n, L = attn_mask.n, query.shape[1]                      # (B, L, H, D), sequence dim 1
        a = orig(query[:, :L - n], key, value, attn_mask=None, **kw)
        b = orig(query[:, L - n:], key[:, L - n:], value[:, L - n:], attn_mask=None, **kw)
        return torch.cat([a, b], dim=1)
    tf.dispatch_attention_fn = dispatch


class _State:
    def __init__(self, mode, fast=False):
        self.mode, self.n, self.cache, self.fast = mode, None, {}, fast

    def mask(self, L, device):
        if self.n is None:
            raise RuntimeError("single block ran before any double block set n")
        if self.fast:
            return SplitMask(self.n)
        k = (L, self.n, str(device))
        if k not in self.cache:
            self.cache = {k: build_mask(L, self.n, self.mode, device)}
        return self.cache[k]


class RoutedDouble:
    """Wraps Flux2AttnProcessor: sequence inside is [text | image], image = [out | src | map]."""

    def __init__(self, inner, state):
        self.inner, self.state = inner, state

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 image_rotary_emb=None):
        if attention_mask is not None:
            raise RuntimeError("E3q: an attention_mask is already being passed; refusing to override it")
        N = hidden_states.shape[1]
        if N % 3:
            raise RuntimeError(f"E3q: image stream of {N} tokens is not [out | src | map] of equal size")
        self.state.n = N // 3
        L = N + (encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 0)
        return self.inner(attn, hidden_states, encoder_hidden_states,
                          self.state.mask(L, hidden_states.device), image_rotary_emb)


class RoutedSingle:
    """Wraps Flux2ParallelSelfAttnProcessor: sequence is [text | out | src | map]."""

    def __init__(self, inner, state):
        self.inner, self.state = inner, state

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        if attention_mask is not None:
            raise RuntimeError("E3q: an attention_mask is already being passed; refusing to override it")
        return self.inner(attn, hidden_states, self.state.mask(hidden_states.shape[1], hidden_states.device),
                          image_rotary_emb)


def install(transformer, mode, check_version=True, fast=None):
    """Replace every block's processor with the routed one. Refuses anything but the stock
    processors of the diffusers version this was read against."""
    import diffusers  # noqa: PLC0415
    if check_version and diffusers.__version__ not in DIFFUSERS_READ:
        raise SystemExit(f"E3q was checked against diffusers {DIFFUSERS_READ} (layout, processor "
                         f"signatures); this is {diffusers.__version__}. Re-read the source first.")
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry  # noqa: PLC0415
    name, _ = _AttentionBackendRegistry.get_active_backend()
    if str(getattr(name, "value", name)) != "native":
        raise SystemExit(f"E3q needs the native (SDPA) attention backend for masks; active: {name}")
    fast = (mode == "mapiso") if fast is None else fast
    if fast and mode != "mapiso":
        raise SystemExit(f"E3q: the split (fast) path exists for mode mapiso only, not {mode}")
    if fast:
        _patch_dispatch()
    state = _State(mode, fast)
    seen = []
    for blk in transformer.transformer_blocks:
        p = blk.attn.processor
        if type(p).__name__ != "Flux2AttnProcessor":
            raise SystemExit(f"E3q: unexpected double-block processor {type(p).__name__}")
        blk.attn.set_processor(RoutedDouble(p, state))
        seen.append("d")
    for blk in transformer.single_transformer_blocks:
        p = blk.attn.processor
        if type(p).__name__ != "Flux2ParallelSelfAttnProcessor":
            raise SystemExit(f"E3q: unexpected single-block processor {type(p).__name__}")
        blk.attn.set_processor(RoutedSingle(p, state))
        seen.append("s")
    out = {"mode": mode, "double": seen.count("d"), "single": seen.count("s"), "diffusers": diffusers.__version__}
    if fast:
        out["kernel"] = "split: two unmasked attention calls (same function as the mask)"
    return out


# ---------------------------------------------------------------- CPU self-test
def _tiny():
    import torch  # noqa: PLC0415
    from diffusers import Flux2Transformer2DModel  # noqa: PLC0415
    torch.manual_seed(0)
    return Flux2Transformer2DModel(patch_size=1, in_channels=16, out_channels=None, num_layers=2,
                                   num_single_layers=2, attention_head_dim=16, num_attention_heads=2,
                                   joint_attention_dim=24, timestep_guidance_channels=32, mlp_ratio=2.0,
                                   axes_dims_rope=(4, 4, 4, 4), rope_theta=2000, guidance_embeds=False).eval()


def _inputs(n_txt, hw=(3, 4), seed=1):
    """[out | src | map] of equal size, ids as the inpaint pipeline builds them (T = 0 / 10 / 20)."""
    import torch  # noqa: PLC0415
    g = torch.Generator().manual_seed(seed)
    h, w = hw
    n = h * w
    x = torch.randn(1, 3 * n, 16, generator=g)
    txt = torch.randn(1, n_txt, 24, generator=g)
    ids = []
    for T in (0, 10, 20):
        ids.append(torch.cartesian_prod(torch.tensor([T]), torch.arange(h), torch.arange(w), torch.arange(1)))
    img_ids = torch.cat(ids)[None]
    txt_ids = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(n_txt))[None]
    return x, txt, img_ids, txt_ids, n


def _run(model, x, txt, img_ids, txt_ids, hook_first=False):
    import torch  # noqa: PLC0415
    cap = {}
    h = None
    if hook_first:
        h = model.transformer_blocks[0].register_forward_hook(lambda m, i, o: cap.__setitem__("b0", o[1].detach()))
    with torch.no_grad():
        out = model(hidden_states=x, encoder_hidden_states=txt, timestep=torch.tensor([0.5]),
                    img_ids=img_ids, txt_ids=txt_ids, return_dict=False)[0]
    if h:
        h.remove()
    return out, cap.get("b0")


def self_test():
    import copy  # noqa: PLC0415
    import torch  # noqa: PLC0415
    base = _tiny()
    fails = []

    def check(name, ok):
        print(("ok   " if ok else "FAIL ") + name)
        if not ok:
            fails.append(name)

    # mask layout: exactly the BLOCKED cells are False, for every mode (text 5, n 4)
    L, n4 = 3 * 4 + 5, 4
    span = {"t": (0, 5), "o": (5, 9), "s": (9, 13), "m": (13, 17)}
    for mode in MODES:
        m = build_mask(L, n4, mode)[0, 0]
        ok = True
        for q in "tosm":
            for k in "tosm":
                blk = m[span[q][0]:span[q][1], span[k][0]:span[k][1]]
                want_blocked = (q, k) in BLOCKED[mode]
                ok &= bool((~blk).all()) if want_blocked else bool(blk.all())
        check(f"{mode} mask: exactly {sorted(BLOCKED[mode])} blocked", ok)
    check("isotext + refs block exactly iso's cells, sharing only the two ref -> output cells",
          BLOCKED["isotext"] | BLOCKED["refs"] == BLOCKED["iso"]
          and BLOCKED["isotext"] & BLOCKED["refs"] == {("s", "o"), ("m", "o")})
    check("notext + isotext = iso, disjoint (Q2 = QT's cut + N's cut)",
          BLOCKED["notext"] | BLOCKED["isotext"] == BLOCKED["iso"] and not BLOCKED["notext"] & BLOCKED["isotext"])
    check("srcout + mapout + cut = isotext, pairwise disjoint (QT's cut in three parts)",
          BLOCKED["srcout"] | BLOCKED["mapout"] | BLOCKED["cut"] == BLOCKED["isotext"]
          and not BLOCKED["srcout"] & BLOCKED["mapout"] and not (BLOCKED["srcout"] | BLOCKED["mapout"]) & BLOCKED["cut"])
    check("cut + refs = iso, disjoint", BLOCKED["cut"] | BLOCKED["refs"] == BLOCKED["iso"]
          and not BLOCKED["cut"] & BLOCKED["refs"])

    # expected behaviour per mode: (source after block 0 independent of the map,
    #   map after block 0 independent of the source, map reaches the source by the end of the pass)
    EXPECT = {"cut": (True, True, True),       # two hops through output / text
              "iso": (True, True, False),      # no path at all
              "isotext": (True, True, True),   # two hops through the text
              "refs": (False, False, True),    # direct: source and map read each other
              "notext": (False, False, True),  # direct: only the text is cut
              "srcout": (False, False, True),  # direct: only source -> output is cut
              "mapout": (False, False, True),  # direct: only map -> output is cut
              "mapiso": (False, True, True)}   # source reads the map; the map reads only itself
    for n_txt in (5, 9):                                      # cond / uncond text lengths differ
        x, txt, ii, ti, n = _inputs(n_txt)
        stock, _ = _run(base, x, txt, ii, ti)
        mods = {}
        for mode in MODES:
            mm = copy.deepcopy(base)
            install(mm, mode, check_version=True)
            mods[mode] = mm
        o_open, _ = _run(mods["open"], x, txt, ii, ti)
        check(f"[txt {n_txt}] open wrapper == stock (allclose 1e-5)", torch.allclose(o_open, stock, atol=1e-5))
        x2 = x.clone()
        x2[:, 2 * n:] += 3 * torch.randn_like(x2[:, 2 * n:])  # perturb the map only
        x3 = x.clone()
        x3[:, n:2 * n] += 3 * torch.randn_like(x3[:, n:2 * n])  # perturb the source only
        for mode, (src_b0, map_b0, reach) in EXPECT.items():
            a, a0 = _run(mods[mode], x, txt, ii, ti, hook_first=True)
            b, b0 = _run(mods[mode], x2, txt, ii, ti, hook_first=True)
            c, c0 = _run(mods[mode], x3, txt, ii, ti, hook_first=True)
            same = torch.allclose(a0[:, n:2 * n], b0[:, n:2 * n], atol=1e-6)
            check(f"[txt {n_txt}] {mode}: map change {'leaves source unchanged' if src_b0 else 'reaches the source'} "
                  f"after block 0", same == src_b0)
            same = torch.allclose(a0[:, 2 * n:], c0[:, 2 * n:], atol=1e-6)
            check(f"[txt {n_txt}] {mode}: source change {'leaves map unchanged' if map_b0 else 'reaches the map'} "
                  f"after block 0", same == map_b0)
            check(f"[txt {n_txt}] {mode}: map change still reaches the output tokens",
                  not torch.allclose(a[:, :n], b[:, :n], atol=1e-4))
            src_final_same = torch.allclose(a[:, n:2 * n], b[:, n:2 * n], atol=1e-6)
            check(f"[txt {n_txt}] {mode}: map change {'DOES' if reach else 'does NOT'} reach the source by the end",
                  (not src_final_same) == reach)
        # E3t: a text change cannot reach the references in block 0 under notext / iso / refs (direct cut),
        # but does under open / isotext; under notext it still reaches them by the end (two hops via output)
        tx2 = txt + 3 * torch.randn_like(txt)
        for mode, direct in (("open", True), ("isotext", True), ("notext", False), ("iso", False), ("refs", False),
                             ("srcout", True), ("mapout", True)):
            a, a0 = _run(mods[mode], x, txt, ii, ti, hook_first=True)
            b, b0 = _run(mods[mode], x, tx2, ii, ti, hook_first=True)
            same = torch.allclose(a0[:, n:], b0[:, n:], atol=1e-6)
            check(f"[txt {n_txt}] {mode}: text change {'reaches' if direct else 'does NOT reach'} the references "
                  f"in block 0", same != direct)
            if mode == "notext":
                check(f"[txt {n_txt}] notext: text change reaches the references by the end (via the output)",
                      not torch.allclose(a[:, n:], b[:, n:], atol=1e-6))
        # E3o: an output change cannot reach the cut reference in block 0, but does reach the other one
        x4 = x.clone()
        x4[:, :n] += 3 * torch.randn_like(x4[:, :n])        # perturb the output only
        for mode, (src_cut, map_cut) in (("open", (False, False)), ("srcout", (True, False)),
                                         ("mapout", (False, True)), ("isotext", (True, True))):
            _, a0 = _run(mods[mode], x, txt, ii, ti, hook_first=True)
            _, d0 = _run(mods[mode], x4, txt, ii, ti, hook_first=True)
            for name, sl, cut in (("source", slice(n, 2 * n), src_cut), ("map", slice(2 * n, None), map_cut)):
                same = torch.allclose(a0[:, sl], d0[:, sl], atol=1e-6)
                check(f"[txt {n_txt}] {mode}: output change {'does NOT reach' if cut else 'reaches'} the {name} "
                      f"in block 0", same == cut)
        # E1d: under mapiso nothing outside the map ever reaches the map tokens (not even by the end)
        for name, xx, tt in (("text", x, txt + 3 * torch.randn_like(txt)), ("output", x4, txt), ("source", x3, txt)):
            a, a0 = _run(mods["mapiso"], x, txt, ii, ti, hook_first=True)
            b, b0 = _run(mods["mapiso"], xx, tt, ii, ti, hook_first=True)
            check(f"[txt {n_txt}] mapiso: {name} change never reaches the map tokens",
                  torch.allclose(a[:, 2 * n:], b[:, 2 * n:], atol=1e-6)
                  and torch.allclose(a0[:, 2 * n:], b0[:, 2 * n:], atol=1e-6))
        # E1d fast path: mapiso as two unmasked calls == mapiso as a boolean mask (outputs and gradients)
        slow = copy.deepcopy(base)
        install(slow, "mapiso", fast=False)
        o_fast, _ = _run(mods["mapiso"], x, txt, ii, ti)
        o_slow, _ = _run(slow, x, txt, ii, ti)
        check(f"[txt {n_txt}] mapiso split == mapiso mask (allclose 1e-5)", torch.allclose(o_fast, o_slow, atol=1e-5))
        grads = []
        for mm in (mods["mapiso"], slow):
            xg = x.clone().requires_grad_(True)
            mm(hidden_states=xg, encoder_hidden_states=txt, timestep=torch.tensor([0.5]), img_ids=ii,
               txt_ids=ti, return_dict=False)[0].square().sum().backward()
            grads.append(xg.grad)
            mm.zero_grad(set_to_none=True)
        check(f"[txt {n_txt}] mapiso split == mask: input gradients (allclose 1e-4)",
              torch.allclose(grads[0], grads[1], atol=1e-4))
        # stock, for contrast: the map reaches the source in the very first block
        _, s0 = _run(base, x, txt, ii, ti, hook_first=True)
        _, s1 = _run(base, x2, txt, ii, ti, hook_first=True)
        check(f"[txt {n_txt}] stock: map change reaches the source in block 0 (the circled block is open)",
              not torch.allclose(s0[:, n:2 * n], s1[:, n:2 * n], atol=1e-4))
    # refusals
    mm = copy.deepcopy(base)
    install(mm, "cut")
    try:
        install(mm, "cut")
        check("install refuses an already-wrapped processor", False)
    except SystemExit:
        check("install refuses an already-wrapped processor", True)
    print("SELF-TEST", "FAILED: " + "; ".join(fails) if fails else "PASSED")
    return not fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
