# Generates docs/figures/e3q_arms.svg: the E3q arms (sitting 3) and the E3q2 arms (sitting 4) as attention masks.
# The grids are read from bench/e3q_attn.build_mask itself (needs torch), not drawn by hand.
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from e3q_attn import build_mask  # noqa: E402

GROUPS = [("text", "#9aa0a6"), ("output", "#e8710a"), ("source", "#1a73e8"), ("map", "#188038")]
C = dict(on="#3c4043", cut="#fce8e6", cutx="#c5221f", ink="#202124", mute="#5f6368", line="#dadce0")


def blocks(mode):
    """4x4 bool: may query group i read key group j. mode None = stock (no mask at all)."""
    n, ntext = 2, 3
    L = ntext + 3 * n
    starts = [0, ntext, ntext + n, ntext + 2 * n]
    if mode is None:
        return [[True] * 4 for _ in range(4)]
    m = build_mask(L, n, mode)[0, 0]
    out = []
    for i, a in enumerate(starts):
        row = []
        for j, b in enumerate(starts):
            sub = m[a:a + (ntext if i == 0 else n), b:b + (ntext if j == 0 else n)]
            assert bool(sub.all()) or not bool(sub.any()), "mask is not block-constant"
            row.append(bool(sub.all()))
        out.append(row)
    return out


ARMS = [
    ("Os", None, "stock re-run of arm O", ["no mask: every token reads every token",
                                           "flash kernel (as trained, as arm O)",
                                           "reproduction check only, not judged"],
     "O vs Os identical 30/30"),
    ("F", "open", "baseline: open mask", ["same reading as Os, but an all-True mask",
                                          "moves SDPA to the masked kernel,",
                                          "so F vs Q / Q2 differ only in the cut"],
     "paint 19/30 · edit-right 7/30"),
    ("Q", "cut", "source ↔ map cut", ["source cannot read map, map cannot read source",
                                      "two-hop path still open: map → output/text",
                                      "→ source (dashed)"],
     "30 cases: no drop · 60 new: paint 30 vs 38 → PASS"),
    ("Q2", "iso", "references isolated", ["source and map each read only themselves",
                                          "no path into the source at all, but refs also",
                                          "stop reading text and output (untrained regime)"],
     "paint 29/30 · edit-right 0/30 → broken"),
    ("QT", "isotext", "E3q2: Q2 with text kept", ["source and map read themselves and the text;",
                                                  "not the output, not each other",
                                                  "map → text → source: two hops via text only"],
     "paint 27/30 · edit-right 2/30 → more paint"),
    ("QE", "refs", "E3q2: refs read only refs", ["source and map read each other, not text/output",
                                                 "circled block open; QE + Q = Q2 (disjoint)",
                                                 "tests whether Q2's break was the outside cut"],
     "paint 30/30 · edit-right 0/30 → broken"),
]

o = []


def t(x, y, s, size=13, fill=C["ink"], anchor="start", weight="normal"):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
             f'font-weight="{weight}">{html.escape(s)}</text>')


def r(x, y, w, h, fill, stroke="none", rx=3):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>')


def ln(x1, y1, x2, y2, stroke, sw=2.5, dash="", arrow=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a = ' marker-end="url(#ah)"' if arrow else ""
    o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{d}{a}/>')


PW, PH, cell, NCOL = 330, 556, 44, 3
W, H = NCOL * PW + 40, 112 + 2 * (PH + 16) + 20
t(20, 34, "E3q / E3q2 arms: who may read whom inside Klein's attention (all 5 double + 20 single blocks)", 18, weight="bold")
t(20, 56, "Sequence [text | output T=0 | source T=10 | map T=20]. Row = query (the token reading), column = key "
          "(the token read).", 12, C["mute"])
t(20, 74, "Dark = allowed, red ✕ = blocked. Grids are read from bench/e3q_attn.build_mask.", 12, C["mute"])

for k, (name, mode, title, lines, result) in enumerate(ARMS):
    x0, y0 = 20 + (k % NCOL) * PW, 112 + (k // NCOL) * (PH + 16)
    yb = y0 - 22 + PH                        # panel bottom
    r(x0 - 6, y0 - 22, PW - 14, PH, "none", stroke=C["line"], rx=8)
    t(x0 + 4, y0, f"{name}  ·  {title}", 15, weight="bold")
    B = blocks(mode)
    gx, gy = x0 + 84, y0 + 40
    t(gx + 2 * cell, gy - 12, "keys (read)", 11, C["mute"], "middle")
    for j, (lab, col) in enumerate(GROUPS):
        r(gx + j * cell + 3, gy - 6, cell - 6, 6, col, rx=2)
        t(gx + j * cell + cell / 2, gy + 4 * cell + 16, lab, 10, col, "middle", "bold")
    for i, (lab, col) in enumerate(GROUPS):
        t(gx - 8, gy + i * cell + cell / 2 + 4, lab, 12, col, "end", "bold")
        for j in range(4):
            x, y = gx + j * cell, gy + i * cell
            if B[i][j]:
                r(x + 2, y + 2, cell - 4, cell - 4, C["on"])
            else:
                r(x + 2, y + 2, cell - 4, cell - 4, C["cut"], stroke=C["cutx"])
                ln(x + 12, y + 12, x + cell - 12, y + cell - 12, C["cutx"], 2)
                ln(x + cell - 12, y + 12, x + 12, y + cell - 12, C["cutx"], 2)
    o.append(f'<text x="{x0 + 2}" y="{gy + 2 * cell}" font-size="11" fill="{C["mute"]}" text-anchor="middle" '
             f'transform="rotate(-90 {x0 + 2} {gy + 2 * cell})">queries (reading)</text>')

    # token-flow sketch: who can carry map content into the source
    fy = gy + 4 * cell + 60
    t(x0 + 4, fy - 14, "Can map content reach the source?  (A → B: B reads A)", 11.5, C["mute"], weight="bold")
    nodes = {"map": (x0 + 30, fy + 40), "output": (x0 + 150, fy + 10), "text": (x0 + 150, fy + 70),
             "source": (x0 + 270, fy + 40)}
    cols = dict(GROUPS)
    reads = lambda q, kk: B[[g for g, _ in GROUPS].index(q)][[g for g, _ in GROUPS].index(kk)]  # noqa: E731
    edges = [("map", "source", ""), ("map", "output", "6 4"), ("map", "text", "6 4"),
             ("output", "source", "6 4"), ("text", "source", "6 4")]
    for a, b, dash in edges:
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        ok = reads(b, a)          # b reads a = content flows a -> b
        ln(x1 + 26, y1, x2 - 30, y2, "#202124" if ok else "#e8eaed", 2.5 if ok else 1.5, dash if ok else "2 4", ok)
        if not ok:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            t(mx, my + 5, "✕", 14, C["cutx"], "middle", "bold")
    for nm, (x, y) in nodes.items():
        r(x - 26, y - 13, 52, 26, cols[nm], rx=13)
        t(x, y + 4, nm, 11, "#fff", "middle", "bold")
    direct = reads("source", "map")
    two_hop = (reads("output", "map") and reads("source", "output")) or (reads("text", "map") and reads("source", "text"))
    verdict = "direct path" if direct else ("two hops only (dashed)" if two_hop else "no path")
    t(x0 + 150, fy + 108, verdict, 12, C["ink"], "middle", "bold")

    ty = fy + 140
    for i, s in enumerate(lines):
        t(x0 + 4, ty + 18 * i, s, 11.5, C["ink"] if i == 0 else C["mute"])
    r(x0 - 2, yb - 40, PW - 22, 30, "#f1f3f4", rx=6)
    t(x0 + 6, yb - 20, result, 12.5, C["ink"], weight="bold")

t(20, H - 14, "Same for every arm: oracle map, region R, arm O's settings (klein-4B, 4 steps, guidance 1.0, seed 0). "
              "Outside R no pixel changes in any arm (latents reset, composite_exact).", 11, C["mute"])

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Helvetica, Arial, sans-serif"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" '
       f'markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#202124"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="#fff"/>' + "".join(o) + "</svg>")
out = Path(__file__).with_name("e3q_arms.svg")
out.write_text(svg)
print("->", out)
