"""E1d: a LoRA that acts on the map tokens only, trained and run with the map isolated (MODERN_BASE_EVAL "E1d").

EasyControl (arXiv 2503.07027, §3.1-3.2) adapts only the condition branch (its "Condition Injection LoRA":
the text and noise projections are untouched) and trains with a mask under which condition tokens do not
query the text or noise tokens. E1d transfers both to Klein inpaint, keeping everything else of E1b's arm C:
- gate: every LoRA delta (the E1b target modules: to_q / to_k / to_v / to_out.0 in the double blocks,
  to_qkv_mlp_proj and attn.to_out in the single blocks) is multiplied by a token gate that is 1 on the map
  tokens and 0 elsewhere. Text, output and source tokens see the base weights exactly.
- mask: bench/e3q_attn.py mode "mapiso" (the map reads only the map; every other row is open).

The map tokens are the last n tokens of every sequence a wrapped layer sees (double-block image stream
[out | src | map], single-block [text | out | src | map]); n = image tokens / 3, taken from the transformer's
hidden_states in a forward pre-hook (the same layout bench/e3q_attn.py indexes from the end).

PEFT's own load path (pipe.load_lora_weights) applies a LoRA to every token, so a gated LoRA must be loaded
with load_gated(); a gated LoRA dir carries MARKER, and the plain path (arm C) refuses such a dir.

CPU self-test (torch, diffusers 0.43, peft):  python bench/map_lora.py --self-test
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MARKER = "map_lora.json"
MASK_MODE = "mapiso"
SPEC = {"gate": "LoRA delta on the map tokens only (last n of every wrapped sequence)", "mask": MASK_MODE,
        "version": 1}


def is_gated(lora_dir) -> bool:
    return lora_dir is not None and (Path(lora_dir) / MARKER).exists()


def write_marker(out_dir):
    (Path(out_dir) / MARKER).write_text(json.dumps(SPEC, indent=1))


def _gated_forward(layer, state):
    import torch  # noqa: PLC0415

    def fwd(x, *args, **kwargs):
        if layer.merged:
            raise RuntimeError("map_lora: a merged LoRA cannot be gated")
        out = layer.base_layer(x, *args, **kwargs)
        if layer.disable_adapters:
            return out
        n, L = state["n"], x.shape[-2]
        if n is None or not 0 < n < L:
            raise RuntimeError(f"map_lora: bad gate (n={n}, sequence {L}); was the pre-hook installed?")
        g = torch.zeros(L, 1, device=x.device)
        g[L - n:] = 1
        for name in layer.active_adapters:
            if name not in layer.lora_A:
                continue
            A, B = layer.lora_A[name], layer.lora_B[name]
            d = B(A(layer.lora_dropout[name](x.to(A.weight.dtype)))) * layer.scaling[name]
            out = out + (d * g.to(d.dtype)).to(out.dtype)
        return out
    return fwd


def gate(transformer):
    """Gate every PEFT LoRA layer in the transformer to the map tokens. Returns the number of layers."""
    if getattr(transformer, "_map_lora_gated", False):
        raise SystemExit("map_lora: transformer already gated")
    state = {"n": None}

    def pre(module, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs.shape[1] % 3:
            raise RuntimeError(f"map_lora: {hs.shape[1]} image tokens is not [out | src | map]")
        state["n"] = hs.shape[1] // 3

    transformer.register_forward_pre_hook(pre, with_kwargs=True)
    k = 0
    for name, mod in transformer.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            if any(mod.use_dora.get(a, False) for a in mod.lora_A) or getattr(mod, "lora_bias", {}).get("default"):
                raise SystemExit(f"map_lora: {name} uses DoRA / LoRA bias, not supported")
            mod.forward = _gated_forward(mod, state)
            k += 1
    if not k:
        raise SystemExit("map_lora: no LoRA layers to gate (load the LoRA first)")
    transformer._map_lora_gated = True
    transformer._map_lora_state = state
    return k


def apply(transformer, check_version=True):
    """Gate + mask on a transformer that already holds the LoRA. Returns the settings to log."""
    from e3q_attn import install  # noqa: PLC0415
    k = gate(transformer)
    attn = install(transformer, MASK_MODE, check_version=check_version)
    return {"gate": f"map tokens only, {k} LoRA layers", "attn": attn}


def load_gated(pipe, lora_dir):
    """The test path for a gated LoRA (arm D, and the training sanity check)."""
    if not is_gated(lora_dir):
        raise SystemExit(f"{lora_dir} has no {MARKER}: not a gated map LoRA")
    pipe.load_lora_weights(lora_dir)
    info = apply(pipe.transformer)
    print(f"gated map LoRA from {lora_dir}: {info['gate']}; attention {info['attn']}")
    return info


# ------------------------------------------------------------------ self-test (CPU) ---
def self_test():
    import copy  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from diffusers import Flux2KleinInpaintPipeline, Flux2KleinPipeline  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model_state_dict  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e1b_train import lora_targets  # noqa: PLC0415
    from e3q_attn import _inputs, _run, _tiny  # noqa: PLC0415
    base = _tiny()
    x, txt, ii, ti, n = _inputs(5)
    ref, _ = _run(base, x, txt, ii, ti)

    def with_lora(b_scale):
        m = copy.deepcopy(base)
        m.add_adapter(LoraConfig(r=4, lora_alpha=4, init_lora_weights="gaussian",
                                 target_modules=lora_targets(m.config.num_single_layers)))
        g = torch.Generator().manual_seed(1)
        for nm, p in m.named_parameters():
            if "lora_B" in nm:
                p.data = b_scale * torch.randn(p.shape, generator=g)
        return m

    # 1. B = 0: gated LoRA + open mask is the base model exactly
    m0 = with_lora(0.0)
    gate(m0)
    from e3q_attn import install  # noqa: PLC0415
    install(m0, "open")
    o0, _ = _run(m0, x, txt, ii, ti)
    assert torch.allclose(o0, ref, atol=1e-5), "B=0 gated LoRA changed the output"
    # 2. the gate is exact at every wrapped layer: delta 0 off the map, nonzero on it
    m1 = with_lora(0.5)
    k = gate(m1)
    assert k == 4 * len(m1.transformer_blocks) + 2 * len(m1.single_transformer_blocks), k   # q,k,v,out.0; qkv_mlp, to_out
    seen = {}

    def hook(name):
        def h(mod, args, out):
            xin = args[0]
            d = (out - mod.base_layer(xin)).abs().amax(-1)[0]     # per token
            seen[name] = (d[:-n].max().item(), d[-n:].min().item(), xin.shape[1])
        return h
    hs = [mod.register_forward_hook(hook(nm)) for nm, mod in m1.named_modules() if hasattr(mod, "lora_A")
          and hasattr(mod, "base_layer")]
    install(m1, MASK_MODE)
    o1, _ = _run(m1, x, txt, ii, ti)
    for h in hs:
        h.remove()
    assert len(seen) == k
    for nm, (off, on, L) in seen.items():
        assert off == 0.0, f"{nm}: LoRA delta off the map tokens ({off})"
        assert on > 0.0, f"{nm}: no LoRA delta on the map tokens"
    lens = {L for _, _, L in seen.values()}
    assert lens == {3 * n, 3 * n + 5}, lens                         # image stream and [text | image]
    # 3. ungated LoRA (what pipe.load_lora_weights alone gives) changes non-map tokens at layer level
    m2 = with_lora(0.5)
    d2 = {}
    hs = [mod.register_forward_hook(lambda mod, a, o, nm=nm: d2.__setitem__(
        nm, (o - mod.base_layer(a[0])).abs().amax(-1)[0][:-n].max().item()))
        for nm, mod in m2.named_modules() if hasattr(mod, "lora_A") and hasattr(mod, "base_layer")]
    _run(m2, x, txt, ii, ti)
    for h in hs:
        h.remove()
    assert all(v > 0 for v in d2.values()), "ungated LoRA should touch every token"
    # 4. the gated, masked model differs from base (the map reaches the output through attention)
    assert not torch.allclose(o1, ref, atol=1e-4)
    # 5. save -> load into a fresh transformer -> apply(): same outputs as the in-memory gated model
    with tempfile.TemporaryDirectory() as td:
        Flux2KleinPipeline.save_lora_weights(td, transformer_lora_layers=get_peft_model_state_dict(m1))
        write_marker(td)
        assert is_gated(td) and not is_gated(None)
        fresh = copy.deepcopy(base)
        sd = Flux2KleinPipeline.lora_state_dict(td)
        sd = sd[0] if isinstance(sd, tuple) else sd
        Flux2KleinInpaintPipeline.load_lora_into_transformer(sd, transformer=fresh)
        info = apply(fresh)
        assert info["attn"]["mode"] == MASK_MODE
        o3, _ = _run(fresh, x, txt, ii, ti)
        assert torch.allclose(o3, o1, atol=1e-5), "reloaded gated LoRA differs from the trained one"
        try:
            gate(fresh)
            raise AssertionError("double gating not refused")
        except SystemExit:
            pass
    print(f"SELF-TEST OK ({k} gated layers; delta exactly 0 off the map at every layer)")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        print(__doc__)
