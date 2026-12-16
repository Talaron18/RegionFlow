"""Per-colour breakdown of an E1y-attn run (R rows, cond pass): map/src/prompt mass and object/limb word per
map colour. Usage: python bench/e1y_attn_colour.py  (reads runs/e1/attn/{base,e1d,e1r}_constr)."""
import sys, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "bench")
import e1y_attn as A
COL = {"red": (220,30,30), "blue": (40,80,230), "grey": (128,128,128)}
def cellcol(mp, gh, gw):
    a = np.asarray(mp.convert("RGB").resize((gw, gh), Image.NEAREST)).reshape(-1,3).astype(int)
    lab = np.full(len(a), "", object)
    for k, c in COL.items(): lab[np.abs(a-np.array(c)).sum(1) < 60] = k
    return lab
for run in ["base_constr", "e1d_constr", "e1r_constr"]:
    print("==", run)
    for d in sorted(p for p in Path("runs/e1/attn", run).iterdir() if p.is_dir()):
        for c in ("map", "both"):
            acc, (gh, gw), in_r, words = A.load_npz(d / f"{c}.npz")
            mass = A._sum_bins(acc, "mass"); word = A._sum_bins(acc, "word")
            nb = A._sum_bins(acc, "nb3_map"); lab = cellcol(Image.open(d/"map.png"), gh, gw)
            row = []
            for k in COL:
                m = in_r & (lab == k)
                if m.sum() == 0: row.append(f"{k}:-"); continue
                pr = (mass[0]+mass[1])[m].mean()
                ow = word[words.index("object")][m].mean() if "object" in words else np.nan
                lw = [word[i][m].mean() for i,w in enumerate(words) if w!="object"]
                row.append(f"{k}[n{m.sum()}] pr{pr:.3f} map{mass[6][m].mean():.3f} 3x3 {nb[m].mean():.3f} src{mass[5][m].mean():.3f} obj{ow:.4f} limb{(lw[0] if lw else np.nan):.4f}")
            print(f"{d.name[2:]:18s} {c:4s} | " + " | ".join(row))
