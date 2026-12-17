"""Tests three claims about E1y-attn runs (cond pass, all steps unless noted), from the key-side records:
  1. R pixels read the SOURCE inside R (the content being replaced) more than its area share.
     srcR = share of R rows' source attention landing on source cells inside R; dens = srcR / (R area share).
  2. The coloured map shape draws the map attention, the grey part does not.
     share of R rows' map attention on red+blue cells, on grey cells, on the photo outside R; density = share / area share.
  3. With a map present, pixels OUTSIDE R also read the map (and read the source less than with no map).
     out-of-R rows: map mass, src mass; src mass in the prompt condition for reference.
Usage: python bench/e1y_attn_claims.py [run ...]   (default: every run dir under runs/e1/attn)"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import e1y_attn as A  # noqa: E402

COL = {"red": (220, 30, 30), "blue": (40, 80, 230), "grey": (128, 128, 128)}


def labels(mp, gh, gw):
    a = np.asarray(mp.convert("RGB").resize((gw, gh), Image.NEAREST)).reshape(-1, 3).astype(int)
    lab = np.full(len(a), "", object)
    for k, c in COL.items():
        lab[np.abs(a - np.array(c)).sum(1) < 60] = k
    return lab


def thirds(acc, key):
    out = {}
    for b, a in acc.items():
        t = b.split("|")
        if t[0] != "cond":
            continue
        s, c = out.get(t[2], (0, 0))
        out[t[2]] = (s + a[key].astype(np.float64), c + int(a["calls"]))
    return {k: s / max(1, c) for k, (s, c) in sorted(out.items())}


def case_stats(d, cond):
    acc, (gh, gw), in_r, words = A.load_npz(d / f"{cond}.npz")
    rs = A._sum_bins(acc, "read_src")
    rf = in_r.mean()
    r = {"Rarea": rf, "srcR": rs[in_r].sum() / rs.sum()}
    r["srcR_dens"] = r["srcR"] / rf
    r["srcR_dens_by_third"] = [v[in_r].sum() / v.sum() / rf for v in thirds(acc, "read_src").values()]
    mass = A._sum_bins(acc, "mass")
    r["out_src"], r["out_map"] = mass[5][~in_r].mean(), mass[6][~in_r].mean()
    r["R_src"], r["R_map"] = mass[5][in_r].mean(), mass[6][in_r].mean()
    if cond != "prompt":
        rm = A._sum_bins(acc, "read_map")
        lab = labels(Image.open(d / "map.png"), gh, gw)
        col = in_r & np.isin(lab, ["red", "blue"])
        grey = in_r & (lab == "grey")
        for k, m in (("col", col), ("grey", grey), ("photo", ~in_r)):
            r[f"map_{k}"] = rm[m].sum() / rm.sum()
            r[f"map_{k}_dens"] = r[f"map_{k}"] / max(m.mean(), 1e-9)
    return r


def main():
    root = Path("runs/e1/attn")
    runs = sys.argv[1:] or [p.name for p in sorted(root.iterdir()) if (p / "meta.json").exists()]
    for run in runs:
        cases = sorted(p for p in (root / run).iterdir() if p.is_dir())
        print(f"\n== {run}  ({', '.join(c.name for c in cases)})")
        print("cond   | src-in-R share (dens; by step third) | map on colour / grey / photo (dens) | "
              "R rows src,map | out-of-R rows src,map")
        for cond in A.CONDS:
            st = [case_stats(c, cond) for c in cases if (c / f"{cond}.npz").exists()]
            if not st:
                continue
            m = lambda k: np.mean([s[k] for s in st])  # noqa: E731
            th = np.mean([s["srcR_dens_by_third"] for s in st], 0)
            mp = (f"{m('map_col'):.2f}/{m('map_grey'):.2f}/{m('map_photo'):.2f} "
                  f"({m('map_col_dens'):.1f}/{m('map_grey_dens'):.1f}/{m('map_photo_dens'):.1f})") if cond != "prompt" else "-"
            print(f"{cond:6s} | {m('srcR'):.2f} of R area {m('Rarea'):.2f} (x{m('srcR_dens'):.1f}; "
                  f"{' '.join(f'{x:.1f}' for x in th)}) | {mp} | {m('R_src'):.3f},{m('R_map'):.3f} | "
                  f"{m('out_src'):.3f},{m('out_map'):.3f}")


if __name__ == "__main__":
    main()
