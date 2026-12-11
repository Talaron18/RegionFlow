# Generates docs/figures/ref_token_marking.svg (diffusers 0.40.0 reading, 2026-12-10).
import html
W = 1240
C = dict(txt="#9aa0a6", out="#e8710a", src="#1a73e8", map="#188038", ref="#7b1fa2",
         on="#3c4043", off="#ffffff", line="#dadce0", ink="#202124", mute="#5f6368", warn="#c5221f")
o = []
def t(x, y, s, size=14, fill=C["ink"], anchor="start", weight="normal", style="normal"):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
             f'font-weight="{weight}" font-style="{style}">{html.escape(s)}</text>')
def r(x, y, w, h, fill, stroke="none", rx=4, sw=1, extra=""):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')
def ln(x1, y1, x2, y2, stroke=C["mute"], sw=1.5, dash=""):
    d = f'stroke-dasharray="{dash}"' if dash else ""
    o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" {d}/>')

def seq(y, blocks):
    """blocks: (x, w, colour, title, lines...)"""
    for x, w, col, title, *lines in blocks:
        r(x, y, w, 44, col, rx=6)
        t(x + w / 2, y + 28, title, 15, "#fff", "middle", "bold")
        for i, s in enumerate(lines):
            t(x + w / 2, y + 66 + 19 * i, s, 13, C["ink"] if i == 0 else C["mute"], "middle", "bold" if i == 0 else "normal")

def matrix(x0, y0, groups, on, title, sub=None, cell=46):
    """groups: [(label, colour)], on[i][j] True if query group i may attend key group j."""
    t(x0, y0, title, 15, weight="bold")
    if sub: t(x0, y0 + 19, sub, 12, C["mute"])
    y0 += 58 if sub else 40
    lx = x0 + 120
    t(lx + len(groups) * cell / 2, y0 - 8, "keys (what is read)", 12, C["mute"], "middle")
    for j, (lab, col) in enumerate(groups):
        r(lx + j * cell + 3, y0, cell - 6, 8, col, rx=2)
    y0 += 14
    for i, (lab, col) in enumerate(groups):
        t(lx - 10, y0 + i * cell + cell / 2 + 5, lab, 13, col, "end", "bold")
        for j in range(len(groups)):
            x, y = lx + j * cell, y0 + i * cell
            if on[i][j]:
                r(x + 2, y + 2, cell - 4, cell - 4, C["on"], rx=3)
            else:
                r(x + 2, y + 2, cell - 4, cell - 4, C["off"], C["line"], rx=3)
                ln(x + 12, y + 12, x + cell - 12, y + cell - 12, C["warn"], 2)
                ln(x + cell - 12, y + 12, x + 12, y + cell - 12, C["warn"], 2)
    o.append(f'<text x="{lx-104}" y="{y0 + len(groups)*cell/2}" font-size="12" fill="{C["mute"]}" text-anchor="middle" '
             f'transform="rotate(-90 {lx-104} {y0 + len(groups)*cell/2})">queries (who reads)</text>')
    return y0 + len(groups) * cell

def grids(x0, y0, labels, cols, note):
    n, g, dx, dy = 6, 17, 125, -40
    for k in reversed(range(len(labels))):
        bx, by = x0 + k * dx, y0 + k * dy + 120
        o.append(f'<g opacity="0.95">')
        for a in range(n):
            for b in range(n):
                hi = (a, b) == (2, 3)
                r(bx + b * g, by + a * g, g - 2, g - 2, cols[k] if hi else "#fff", cols[k], rx=1, sw=1)
        o.append('</g>')
        t(bx, by + n * g + 16, labels[k], 13, cols[k], weight="bold")
    # connect the highlighted cell across grids
    pts = [(x0 + k * dx + 3 * g + 7, y0 + k * dy + 120 + 2 * g + 7) for k in range(len(labels))]
    for (a, b), (c, d) in zip(pts, pts[1:]):
        ln(a, b, c, d, C["ink"], 1.5, "4 3")
    for i, s in enumerate(note):
        t(x0, y0 + 265 + 18 * i, s, 13, C["ink"] if i == 0 else C["mute"], weight="bold" if i == 0 else "normal")

# ------------------------------------------------------------------ title
t(40, 44, "How reference images enter the editor: what the diffusers 0.40.0 code does", 22, weight="bold")
t(40, 68, "Read from the pipeline + transformer source and the model configs on the Hub. Panels A–C are what the code does; panel D is an idea, not code.", 13, C["mute"])

# ------------------------------------------------------------------ A: Klein inpaint
y = 110
r(20, y - 26, W - 40, 600, "none", C["line"], 10)
t(40, y, "A. FLUX.2 Klein inpaint — our E1b-zero / E3r / LoRA path", 18, weight="bold")
t(40, y + 21, "Flux2KleinInpaintPipeline(image=source, mask_image=mask, image_reference=map) · bench/e1_inpaint.py:inpaint · klein-4B (zero-shot), klein-base-4B (LoRA)", 12, C["mute"])
t(40, y + 62, "one joint sequence →", 13, C["mute"])
seq(y + 40, [
    (190, 140, C["txt"], "text", "prompt tokens"),
    (340, 250, C["out"], "output (noisy)", "T = 0", "starts as the noised source"),
    (600, 250, C["src"], "source (clean copy)", "T = 10", "pipeline adds `image` as ref #1"),
    (860, 250, C["map"], "map (clean)", "T = 20", "image_reference = ref #2"),
])
t(1120, y + 62, "→ predict noise", 13, C["mute"])
t(1120, y + 80, "for output only", 13, C["mute"])
# timestep row
ty = y + 150
t(40, ty + 4, "timestep the block sees:", 13, C["mute"])
for x, w in [(340, 250), (600, 250), (860, 250)]:
    r(x, ty - 14, w, 26, "#f1f3f4", rx=13)
    t(x + w / 2, ty + 4, "current t (same for all)", 13, C["ink"], "middle")
grids(70, ty + 50, ["output T=0", "source T=10", "map T=20"], [C["out"], C["src"], C["map"]],
      ["Same (h, w) grid for all three images.",
       "RoPE axes (T, H, W, L), 32 dims each, theta 2000.",
       "Map pixel (h,w) sits at the same spatial position as",
       "source pixel (h,w); only the T number differs (10 vs 20).",
       "No name, no separate timestep."])
matrix(720, ty + 40, [("text", C["txt"]), ("output", C["out"]), ("source", C["src"]), ("map", C["map"])],
       [[1] * 4] * 4, "Attention: no mask", "Flux2AttnProcessor, attention_mask=None → every block reads every block")

# ------------------------------------------------------------------ B: Qwen
y = 750
r(20, y - 26, W - 40, 450, "none", C["line"], 10)
t(40, y, "B. Qwen-Image-Edit-2511 — our plain-Qwen arm", 18, weight="bold")
t(40, y + 21, "QwenImageEditPlusPipeline(image=[img1, img2]) · config: axes_dims_rope (16, 56, 56), zero_cond_t: true", 12, C["mute"])
seq(y + 40, [
    (40, 290, C["txt"], "text  (VL encoder)", "“Picture 1: <img> Picture 2: <img> …”", "each image also named in the prompt"),
    (340, 250, C["out"], "output (noisy)", "frame 0", "timestep = current t"),
    (600, 250, C["ref"], "image 1 (clean)", "frame 1", "timestep = 0  (zero_cond_t)"),
    (860, 250, C["ref"], "image 2 (clean)", "frame 2", "timestep = 0  (zero_cond_t)"),
])
t(40, y + 175, "Three markers per reference:", 14, weight="bold")
for i, s in enumerate(["1. position: frame index 1, 2, …  (H, W centred and shared)",
                       "2. text: “Picture N” tokens from the vision-language encoder",
                       "3. timestep: refs modulated as clean (t = 0), output with current t"]):
    t(60, y + 199 + 21 * i, s, 13)
t(40, y + 280, "Still no restriction on who reads whom:", 14, weight="bold")
t(60, y + 302, "the joint mask only drops text padding;", 13)
t(60, y + 321, "the processor refuses any external mask.", 13)
matrix(720, y + 180, [("text", C["txt"]), ("output", C["out"]), ("image 1", C["ref"]), ("image 2", C["ref"])],
       [[1] * 4] * 4, "Attention: no mask (padding only)")

# ------------------------------------------------------------------ C + D
y = 1230
r(20, y - 26, W - 40, 470, "none", C["line"], 10)
t(40, y, "C. Existing hook: Flux2KVAttnProcessor (pipeline_flux2_klein_kv)", 18, weight="bold")
t(40, y + 21, "references read only themselves; output still reads them", 12, C["mute"])
G = [("text", C["txt"]), ("output", C["out"]), ("source", C["src"]), ("map", C["map"])]
matrix(40, y + 50, G, [[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]],
       "half a quarantine", "all reference tokens (source + map) form one block that reads only itself")
t(40, y + 340, "Refs cannot be changed by the output,", 13)
t(40, y + 359, "but the output can still copy from them.", 13)

t(640, y, "D. Idea, not in code, not tested: region-routed attention", 18, fill=C["warn"], weight="bold")
t(640, y + 21, "output split by the graph's target region; mask built in the same attention call", 12, C["mute"])
G2 = [("text", C["txt"]), ("out ∈ region", C["out"]), ("out ∉ region", C["out"]), ("source", C["src"]), ("map", C["map"])]
matrix(640, y + 50, G2,
       [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 0], [0, 0, 0, 1, 1], [0, 0, 0, 1, 1]],
       "map read only inside the target region", cell=42)
t(640, y + 340, "In our inpaint path this changes no pixel outside R: the pipeline resets", 13)
t(640, y + 359, "latents outside the mask every step and composite_exact pastes the source back.", 13)
t(640, y + 378, "It matters only for mask-free editors. Inside R, source and map stay open.", 13)

# legend
ly = y + 420
r(40, ly - 13, 18, 18, C["on"], rx=3); t(66, ly + 1, "attends", 13)
r(150, ly - 13, 18, 18, "#fff", C["line"], rx=3); ln(154, ly - 9, 164, ly + 1, C["warn"], 2); ln(164, ly - 9, 154, ly + 1, C["warn"], 2)
t(176, ly + 1, "blocked", 13)
t(270, ly + 1, "source: diffusers 0.40.0 (pipelines/flux2, pipelines/qwenimage, models/transformers/transformer_flux2.py, transformer_qwenimage.py)", 12, C["mute"])

H = 1730
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#fff"/>' + "".join(o) + "</svg>")
open("/home/user/RegionFlow/docs/figures/ref_token_marking.svg", "w").write(svg)
