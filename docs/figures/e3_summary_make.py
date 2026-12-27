# Generates docs/figures/e3_summary.svg: the E3q / E3q2 / E3q-n / paint-shape / E3t / E3o series on one page.
# Left: which attention read was cut and what it did (numbers from MODERN_BASE_EVAL, sections named in the table).
# Right: the experiments in order, with their ruled verdicts. Hand-laid; no torch needed.
import html
from pathlib import Path

OUT = Path(__file__).resolve().parent / "e3_summary.svg"
G = {"text": "#9aa0a6", "output": "#e8710a", "source": "#1a73e8", "map": "#188038"}
INK, MUTE, LINE = "#202124", "#5f6368", "#dadce0"
PASS, KILL, INC, POST = "#188038", "#c5221f", "#b06000", "#7b1fa2"
W, H = 1500, 980
o = []


def t(x, y, s, size=13, fill=INK, anchor="start", weight="normal", italic=False):
    st = ' font-style="italic"' if italic else ""
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
             f'font-weight="{weight}"{st}>{html.escape(s)}</text>')


def lines(x, y, rows, size=12.5, fill=INK, dy=17, weight="normal"):
    for i, s in enumerate(rows):
        t(x, y + i * dy, s, size, fill, weight=weight)


def r(x, y, w, h, fill, stroke="none", rx=6, sw=1.2):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
             f'stroke-width="{sw}"/>')


def arrow(x1, y1, x2, y2, col, sw=3, dash="", both=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    mid = col.lstrip("#")
    s = f' marker-start="url(#s{mid})"' if both else ""
    o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}"{d}'
             f' marker-end="url(#e{mid})"{s}/>')


def node(cx, cy, name):
    r(cx - 62, cy - 24, 124, 48, "white", G[name], rx=24, sw=3)
    t(cx, cy + 6, name, 16, G[name], "middle", "bold")


def badge(x, y, word, col):
    w = 9 * len(word) + 16
    r(x, y - 15, w, 21, col, rx=10)
    t(x + w / 2, y, word, 12, "white", "middle", "bold")
    return w


cols = {PASS, KILL, INC, POST, MUTE, "#1a73e8"}
o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica, Arial, sans-serif">')
o.append("<defs>" + "".join(
    f'<marker id="e{c.lstrip("#")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" '
    f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
    f'<marker id="s{c.lstrip("#")}" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="5" markerHeight="5" '
    f'orient="auto"><path d="M10,0 L0,5 L10,10 z" fill="{c}"/></marker>' for c in cols) + "</defs>")
r(0, 0, W, H, "white", rx=0)

t(30, 42, "Where does the map's paint come from?  Attention routing in Klein inpaint (E3 series, 2026-12-10 → 12)",
  22, weight="bold")
t(30, 66, "Zero-shot FLUX.2 Klein-4B, oracle layout map as a reference image, one seed per case. Sequence: "
  "[text | output | source | map]; references differ only in RoPE T.", 13.5, MUTE)

# ------------------------------------------------------------------ left: the paths
LX, LY = 30, 92
r(LX, LY, 650, 600, "#f8f9fa", LINE)
t(LX + 18, LY + 28, "What each cut showed", 16, weight="bold")
t(LX + 18, LY + 48, "arrow = information flow: the arrow head's tokens read the tail's", 12, MUTE, italic=True)
TX, TY = LX + 325, LY + 95           # text
SX_, SY = LX + 110, LY + 225         # source
MX_, MY = LX + 540, LY + 225         # map
OX, OY = LX + 325, LY + 355          # output


def tag(x, y, k, col):
    o.append(f'<circle cx="{x}" cy="{y}" r="12" fill="white" stroke="{col}" stroke-width="2.5"/>')
    t(x, y + 5, k, 13, col, "middle", "bold")


arrow(SX_ + 66, SY, MX_ - 66, MY, "#1a73e8", 3, both=True)                 # 1 source <-> map (Q)
arrow(TX - 50, TY + 26, SX_ + 30, SY - 28, POST, 3)                         # 2 refs read the text (N)
arrow(TX + 50, TY + 26, MX_ - 30, MY - 28, POST, 3)
arrow(OX + 58, OY - 20, MX_ - 22, MY + 28, PASS, 3)                         # 3 map reads output (MX)
arrow(OX - 58, OY - 20, SX_ + 22, SY + 28, KILL, 3)                         # 4 source reads output (SX)
arrow(SX_ + 40, SY + 26, OX - 66, OY - 2, "#9aa0a6", 1.6, "5 4")            # output reads refs: never cut
arrow(MX_ - 40, MY + 26, OX + 66, OY - 2, "#9aa0a6", 1.6, "5 4")
for (cx, cy), name in (((TX, TY), "text"), ((SX_, SY), "source"), ((MX_, MY), "map"), ((OX, OY), "output")):
    node(cx, cy, name)
tag(LX + 325, LY + 225, "1", "#1a73e8")
tag(LX + 205, LY + 152, "2", POST)
tag(LX + 445, LY + 152, "2", POST)
tag(LX + 455, LY + 300, "3", PASS)
tag(LX + 195, LY + 300, "4", KILL)
t(LX + 325, LY + 298, "dashed: output reads refs", 11, MUTE, "middle")
t(LX + 325, LY + 312, "(the route in; never cut)", 11, MUTE, "middle")

legend = [
    ("1", "#1a73e8", "source ↔ map, cut in Q", "a small share of the paint: 38 → 30 / 60, b 8 c 0, edit not worse (E3q-n)"),
    ("2", POST, "refs read the text, cut in N",
     "decides the kind: with it a copy of the layout, without it flat colour + hallucination (E3t)"),
    ("3", PASS, "map reads the output, cut in MX", "cut → arm and object copied in the map's shapes, blue b 23 c 6 (E3o)"),
    ("4", KILL, "source reads the output, cut in SX",
     "cut → the grey R region copied as a halo, b 25 c 3 (post hoc, checked by eye)"),
    ("2+3+4", MUTE, "all of the refs' outside reads (Q2, QE)",
     "edit breaks, edit-right 0 / 30; 3+4 with text kept (QT): paint 27 / 30, edit-right 2 / 30"),
]
ly = LY + 420
for k, col, head, body in legend:
    if len(k) == 1:
        tag(LX + 34, ly - 5, k, col)
    else:
        t(LX + 34, ly, k, 11, col, "middle", "bold")
    t(LX + 58, ly, head, 13, col, weight="bold")
    t(LX + 58, ly + 17, body, 11.8, INK)
    ly += 36

# ------------------------------------------------------------------ right: the experiments
RX, RY = 700, 92
r(RX, RY, 770, 600, "white", LINE)
t(RX + 18, RY + 28, "The experiments, in order", 16, weight="bold")
rows = [
    ("E3q", "sitting 3 · 30 cases · judged", INC, "INCONCLUSIVE",
     ["F / Q (source ↔ map cut) / Q2 (refs isolated).",
      "Q: paint 19 → 15, below the bar. Q2: edit broken (0 / 30)."]),
    ("E3q2", "sitting 4 · 30 cases · judged", KILL, "KILL",
     ["QT (refs cut from output, keep text): more paint, 27 / 30.",
      "QE (refs read only refs): edit broken. No mask variant helps."]),
    ("E3q-n", "sitting 5 · 60 new · judged", PASS, "PASS",
     ["Q vs F again on held-out cases: paint 30 vs 38 (b 8, c 0,",
      "p .008), edit not worse. Source ↔ map carries a small share."]),
    ("paint shape", "post hoc · 30 cases · pixels", POST, "POST HOC",
     ["Q2 ≈ QE (5.9 levels apart). QT copies the map in place:",
      "blue on the map's arm 0.56 vs chance 0.21."]),
    ("E3t", "60 new · automatic · blue share", PASS, "A PASS · B PASS",
     ["A: QT vs Q2 layout share b 20, c 6 (replicates). B: F vs N",
      "(refs can't read text) b 16, c 5; margin one case."]),
    ("E3o", "60 new · automatic · blue mass", PASS, "PASS (MX)",
     ["MX (map can't read output) raises blue paint, b 23, c 6.",
      "SX (source can't read output) paints the grey halo instead."]),
]
y = RY + 58
for name, sub, col, verdict, body in rows:
    r(RX + 14, y, 742, 82, "#f8f9fa", LINE)
    r(RX + 14, y, 6, 82, col, rx=2)
    t(RX + 32, y + 24, name, 15, weight="bold")
    t(RX + 32, y + 43, sub, 11.5, MUTE)
    badge(RX + 32, y + 68, verdict, col)
    lines(RX + 262, y + 26, body, 12.5, dy=19)
    y += 90

# ------------------------------------------------------------------ bottom: findings
BY = 710
r(30, BY, 1440, 250, "#fef7e0", "#f9ab00")
t(48, BY + 30, "Findings", 17, weight="bold")
find = [
    ("1", "The map leaks through attention, and the paths that carry its meaning are the ones it leaks through.",
     "Reading: text reads tell the map's tokens what they are; output reads keep them tied to the image being made."),
    ("2", "Different reads leak different parts of the map.",
     "Map cut from the output → the arm / object colours are copied; source cut from the output → the grey R region"
     " is copied (post hoc); refs cut from the text → the copy loses its shape."),
    ("3", "No zero-shot mask gives clean edits.",
     "The best, Q, removes paint in about 1 case in 8 without hurting the edit. Cutting text and output together "
     "puts the model outside its training and breaks the edit."),
    ("4", "Published fixes train the routing instead (EasyControl: condition tokens may not read text / noise).",
     "A LoRA on the map tokens trained with such a mask is the untested next step; it needs a request and a kill "
     "criterion."),
]
fy = BY + 60
for k, head, body in find:
    o.append(f'<circle cx="60" cy="{fy - 5}" r="11" fill="#f9ab00"/>')
    t(60, fy, k, 13, "white", "middle", "bold")
    t(82, fy, head, 14, weight="bold")
    t(82, fy + 19, body, 12.5, MUTE)
    fy += 47
t(1452, BY + 238, "Scope: one model, one seed, oracle map; judged sittings by Claude, checked by the user; "
  "automatic measures blue-only (grey post hoc).", 11, MUTE, "end", italic=True)
o.append("</svg>")
OUT.write_text("\n".join(o))
print(OUT)
