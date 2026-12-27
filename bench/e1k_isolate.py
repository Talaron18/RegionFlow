"""E1k: isolate chosen SOURCE tokens inside FLUX.2 Klein inpaint, so no other token can read them.

Sequence (diffusers 0.40.0 / 0.43.0, see bench/e3q_attn.py): [text | out n | src n | map n], one grid for all
three images, row-major cells. Here a set of source cells (`cells`, (n,) bool) is cut off: every row except those
source tokens themselves gets False on their keys, in every double and single block, in the cond and the uncond
pass. Nothing else ever reads them, so their content cannot reach the output by any number of hops: they are
removed in effect, while the rest of the source (and the map, the text) stays readable. The blocked source tokens
still read everything; their own states are computed and then never used.

This is not E1m G. G greyed the pixels of R in the source image, so those keys stayed, carrying grey plus
position. Here the keys are gone.

The narrow version (only out-inside-R rows lose the keys) leaks: every other row still reads them and R reads
those rows, so the self-test shows the content still reaches the output under it. It is not an arm.

Arms (MODERN_BASE_EVAL "E1k"): O = cells empty (same processors and kernel, everything readable);
X_old = cells touching old_y; X_R = cells touching R_y. Cells are taken with pool_mask(...) > 0 (any overlap).

CPU self-test (needs torch + diffusers 0.40.0 or 0.43.0):  python bench/e1k_isolate.py --self-test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

PATCH = 16                       # pixels per token cell (VAE 8 x patch 2), as bench/e1y_attn.py


def build_iso_mask(L, n, cells, device=None):
    """(1, 1, L, L) bool, True = query may read key. Layout [text (L-3n) | out n | src n | map n]."""
    import torch  # noqa: PLC0415
    cells = torch.as_tensor(np.asarray(cells, bool), device=device)
    if n <= 0 or L <= 3 * n or cells.numel() != n:
        raise ValueError(f"bad layout: L={L}, n={n}, cells={cells.numel()}")
    m = torch.ones(L, L, dtype=torch.bool, device=device)
    idx = (L - 2 * n) + torch.nonzero(cells).flatten()
    if idx.numel():
        m[:, idx] = False
        m[idx[:, None], idx] = True              # the isolated tokens may read each other
    return m[None, None]


class IsoState:
    """Mask provider for e3q_attn.RoutedDouble / RoutedSingle (they set .n from the double block's 3n tokens)."""

    def __init__(self):
        self.n, self.cells, self.cache, self.calls = None, None, {}, 0

    def set_cells(self, cells):
        self.cells = np.asarray(cells, bool).reshape(-1)
        self.cache, self.calls = {}, 0

    def mask(self, L, device):
        if self.n is None:
            raise RuntimeError("E1k: single block ran before any double block set n")
        if self.cells is None:
            raise RuntimeError("E1k: cells not set for this image")
        if self.cells.size != self.n:
            raise RuntimeError(f"E1k: {self.cells.size} cells for an image of {self.n} tokens; grid wrong")
        k = (L, self.n, str(device))
        if k not in self.cache:
            self.cache = {k: build_iso_mask(L, self.n, self.cells, device)}
        self.calls += 1
        return self.cache[k]


def install(transformer, check_version=True):
    """Wrap every block's stock processor so it always passes the isolation mask. Returns the IsoState."""
    import diffusers  # noqa: PLC0415
    from e3q_attn import DIFFUSERS_READ, RoutedDouble, RoutedSingle  # noqa: PLC0415
    if check_version and diffusers.__version__ not in DIFFUSERS_READ:
        raise SystemExit(f"E1k was read against diffusers {DIFFUSERS_READ}; this is {diffusers.__version__}")
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry  # noqa: PLC0415
    name, _ = _AttentionBackendRegistry.get_active_backend()
    if str(getattr(name, "value", name)) != "native":
        raise SystemExit(f"E1k needs the native (SDPA) attention backend for masks; active: {name}")
    state = IsoState()
    for blk in transformer.transformer_blocks:
        p = blk.attn.processor
        if type(p).__name__ != "Flux2AttnProcessor":
            raise SystemExit(f"E1k: unexpected double-block processor {type(p).__name__}")
        blk.attn.set_processor(RoutedDouble(p, state))
    for blk in transformer.single_transformer_blocks:
        p = blk.attn.processor
        if type(p).__name__ != "Flux2ParallelSelfAttnProcessor":
            raise SystemExit(f"E1k: unexpected single-block processor {type(p).__name__}")
        blk.attn.set_processor(RoutedSingle(p, state))
    return state


def cells_for(mask_full, win, model_wh):
    """(gh*gw,) bool: token cells of the window crop that touch `mask_full` (any overlap)."""
    from klein_grounding_probe import pool_mask  # noqa: PLC0415
    x0, y0, x1, y1 = win
    w, h = model_wh
    return pool_mask(mask_full[y0:y1, x0:x1], h // PATCH, w // PATCH).reshape(-1) > 0


# ---------------------------------------------------------------- CPU self-test
def self_test():
    import copy  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from e3q_attn import _inputs, _run, _tiny  # noqa: PLC0415
    fails = []

    def check(name, ok):
        print(("ok   " if ok else "FAIL ") + name)
        if not ok:
            fails.append(name)

    # layout: text 5, n 4, cells {1, 3}
    L, n = 17, 4
    cells = np.array([False, True, False, True])
    m = build_iso_mask(L, n, cells)[0, 0]
    blk = [L - 2 * n + 1, L - 2 * n + 3]
    other = [i for i in range(L) if i not in blk]
    check("mask: blocked source keys False for every other row", not m[other][:, blk].any())
    check("mask: blocked source rows read every key", bool(m[blk].all()))
    check("mask: every other key open", bool(m[:, other].all()))
    check("mask: empty cells = all True", bool(build_iso_mask(L, n, np.zeros(n, bool)).all()))

    base = _tiny()
    for n_txt in (5, 9):                                    # cond / uncond text lengths differ
        x, txt, ii, ti, n = _inputs(n_txt)                  # grid 3 x 4, n = 12
        cells = np.zeros(n, bool)
        cells[[1, 2, 5, 6]] = True                          # a 2 x 2 block of source cells
        sidx = n + np.nonzero(cells)[0]                      # their positions in the image stream
        keep = np.setdiff1d(np.arange(3 * n), sidx)
        stock, _ = _run(base, x, txt, ii, ti)
        mm = copy.deepcopy(base)
        st = install(mm)
        st.set_cells(np.zeros(n, bool))
        o_open, _ = _run(mm, x, txt, ii, ti)
        check(f"[txt {n_txt}] O (empty cells) == stock (allclose 1e-5)", torch.allclose(o_open, stock, atol=1e-5))
        check(f"[txt {n_txt}] mask applied in every block (4 calls)", st.calls == 4)
        x2 = x.clone()
        x2[:, sidx] += 3 * torch.randn_like(x2[:, sidx])     # change only the isolated source tokens
        st.set_cells(cells)
        a, _ = _run(mm, x, txt, ii, ti)
        b, _ = _run(mm, x2, txt, ii, ti)
        check(f"[txt {n_txt}] X: change in isolated source cells reaches NO other token by the end (atol 1e-6)",
              torch.allclose(a[:, keep], b[:, keep], atol=1e-6))
        x3 = x.clone()
        free = n + np.nonzero(~cells)[0][:2]
        x3[:, free] += 3 * torch.randn_like(x3[:, free])
        c, _ = _run(mm, x3, txt, ii, ti)
        check(f"[txt {n_txt}] X: change in a readable source cell still reaches the output",
              not torch.allclose(a[:, :n], c[:, :n], atol=1e-4))
        sa, _ = _run(base, x, txt, ii, ti)
        sb, _ = _run(base, x2, txt, ii, ti)
        check(f"[txt {n_txt}] stock: the same change reaches the output",
              not torch.allclose(sa[:, :n], sb[:, :n], atol=1e-4))
        # the narrow version (only out rows over those cells lose the keys) leaks through other rows
        nm = copy.deepcopy(base)
        nst = install(nm)

        def narrow(L_, dev, _st=nst):
            nn = _st.n
            mk = torch.ones(L_, L_, dtype=torch.bool, device=dev)
            q = (L_ - 3 * nn) + torch.nonzero(torch.as_tensor(cells)).flatten()
            mk[q[:, None], (L_ - 2 * nn) + torch.nonzero(torch.as_tensor(cells)).flatten()] = False
            return mk[None, None]
        nst.mask = narrow
        na, _ = _run(nm, x, txt, ii, ti)
        nb, _ = _run(nm, x2, txt, ii, ti)
        leak = float((na[:, :n] - nb[:, :n]).abs().max())
        check(f"[txt {n_txt}] narrow mask leaks: the change reaches the out tokens (max {leak:.1e}; "
              f"isolation: {float((a[:, :n] - b[:, :n]).abs().max()):.1e})", leak > 1e-4)
    st.set_cells(np.zeros(5, bool))
    try:
        _run(mm, x, txt, ii, ti)
        check("wrong-size cells refused", False)
    except RuntimeError:
        check("wrong-size cells refused", True)
    ok = cells_for(np.pad(np.ones((2, 2), bool), ((14, 16), (30, 0))), (0, 0, 32, 32), (32, 32))
    check("cells_for: any overlap counts (2x2 px corner touches 1 of 4 cells)", ok.tolist() == [False, True, False, False])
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
