"""Prompt-wording test (MODERN_BASE_EVAL "Prompt wording"): does the E1b LoRA leave old arms on the E1 images because
their prompts are not worded like its training prompts? Inference only, the E1b LoRA, seed 0.

  part R (renders, mechanism): the 18 E3 scenes where the arm moves and is visible, oracle map. The logged OL output
         (training wording) against the same run with E1-style wording (RENDER_E1_STYLE).
  part E (E1 images, benefit) : the 30 E1 cases, E1y construction map. The logged Cy output (E1 wording) against the
         same run with training wording (train_prompt).
Only the prompt changes; MAP_SUFFIX stays. Automatic outcome `copied`: the source's fine detail survives on the old arm
(correlation of image gradients, output vs source, >= COPY_T, on visible old-arm pixels away from the new arm / object).

    python bench/prompt_test.py --self-test
    python bench/prompt_test.py --calibrate                       # CPU: the measure on known answers
    python bench/prompt_test.py --generate --lora /data/lora/e1b  # GPU: 2 checks + 18 + 30 images
    python bench/prompt_test.py --score                           # CPU: numbers + side-by-side sheets of every pair
    python bench/prompt_test.py --panels / --score-panels         # only if part E passes: 60 blind panels
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafts as D  # noqa: E402
import e1_inpaint as E  # noqa: E402

OUT = Path("runs/prompt_test")
E_OUT = E.OUT / "out_prompt_train"           # stem names as every E1 arm, so the E1 panels code can read it
COPY_T, MIN_PX, CLEAR_PX = 0.6, 60, 4
CHECK_LIMIT = 2.0                            # mean abs difference inside R allowed when repeating a logged output
PANEL_ARMS, PANEL_DIR, PANEL_SEED = (("W0", "out_e1y_constr"), ("W1", "out_prompt_train")), "blind_prompt", 10
GUARDS = ("no_object", "residue", "map colour", "degraded", "identity", "wrong_owner", "removed")

# part E, left out of the count before any image (seen on the Cy outputs): the drawn `old` mask, away from the new arm,
# covers something that should stay (a neighbour's shoulder, wood and sky, a cloak, the meadow)
MASK_OFF = ("T-byern-trophy", "T-yama4-flag", "T-botticelli-basket", "T-monet2-balloon")

RAISE, HIGH, CHEST, LOW, FWD = ("raised up to the side", "raised straight up", "bent in front of the chest",
                                "lowered at the side, slightly forward", "held out forward")
# E1 case -> (the person's own side, training pose words, object, medium). Sides read from the images by Claude
# (facing the camera, the person's left is on the image's right). None = both arms: the template has no such sentence.
TRAIN = {
    "T-tsurugi-umbrella": ("right", HIGH, "the handle of an open red umbrella", "photo"),
    "T-alps3-wine": ("left", CHEST, "a stemmed glass of red wine", "photo"),
    "T-alps4-flag": ("left", RAISE, "the pole of a red flag", "photo"),
    "T-alps5-mug": (None, CHEST, "a white mug", "photo"),
    "T-alps6-guitar": (None, CHEST, "an acoustic guitar", "photo"),
    "T-apls1-umbrella": ("left", RAISE, "the handle of an open red umbrella", "photo"),
    "T-army-flag": ("right", LOW, "the stick of a small American flag", "photo"),
    "T-byern-trophy": (None, CHEST, "a large silver trophy", "photo"),
    "T-byern1-ball": ("left", CHEST, "a white football", "photo"),
    "T-grad1-diploma": ("left", HIGH, "a rolled white diploma", "photo"),                  # side: crowded, check
    "T-grad3-diploma": ("left", HIGH, "a rolled white diploma", "photo"),
    "T-hsm1-balloon": ("right", HIGH, "the string of a round red balloon", "photo"),
    "T-hsm2-bouquet": ("right", CHEST, "a bouquet of pink and white flowers", "photo"),
    "T-nasdaq-mic": ("left", CHEST, "a black handheld microphone", "photo"),               # side: profile, check
    "T-spb1-helmet": ("left", LOW, "a navy blue American football helmet", "photo"),
    "T-spb3-football": ("right", CHEST, "a brown American football", "photo"),
    "T-tsurugidake-flag": ("left", RAISE, "the pole of a red flag", "photo"),
    "T-kon1-tea": ("right", CHEST, "a white teacup", "anime illustration"),
    "T-kon2-branch": ("right", RAISE, "a cherry blossom branch", "anime illustration"),
    "T-yama1-umbrella": ("right", HIGH, "the handle of an open red umbrella", "anime illustration"),
    "T-yama3-icecream": ("left", RAISE, "an ice cream cone with a pink scoop", "anime illustration"),
    "T-yama4-flag": ("right", RAISE, "the stick of a small red flag", "anime illustration"),
    "T-yama5-camera": ("right", HIGH, "a small black camera", "anime illustration"),
    "T-botticelli-basket": ("left", FWD, "a woven basket of fruit", "Botticelli tempera painting"),   # profile, check
    "T-davinci1-candle": ("left", FWD, "a tall lit white candle", "Renaissance oil painting"),        # profile, check
    "T-monet1-bouquet": ("right", CHEST, "a small bouquet of flowers", "impressionist oil painting"),
    "T-monet2-balloon": ("right", RAISE, "the string of a round red balloon", "impressionist oil painting"),
    "T-nemzeti-flag": ("right", LOW, "the pole of a tall red flag", "19th-century academic oil painting"),
    "T-rambrandt1-lantern": ("left", RAISE, "a small brass lantern", "Rembrandt oil painting"),
    "T-rambrandt2-book": ("left", CHEST, "a closed leather-bound book", "Rembrandt oil painting"),
}
# E3 scene -> the same edit worded as runs/e1/prompts.json words it: his / her, sleeve, free pose words, background
RENDER_E1_STYLE = {
    "e3_003": "her arm in a dark striped shirt sleeve stretched out in front of her, her hand holding a closed orange "
              "book, stone wall behind, 3D render",
    "e3_004": "her bare arm lifted high above her shoulder, her hand holding a black microphone, dark trees behind, 3D render",
    "e3_005": "her arm in a striped shirt sleeve bent, her hand holding a red ball at her waist, dark skirt and grass "
              "behind, 3D render",
    "e3_012": "her arm in a striped shirt sleeve lifted, her hand holding an open black umbrella over her head, cloudy "
              "sky and hills behind, 3D render",
    "e3_016": "his arm in a blue T-shirt lifted beside his head, his hand holding a yellow glass bottle, rocky hillside "
              "behind, 3D render",
    "e3_017": "his arm in a black suit sleeve lifted beside him, his hand holding a red ball, bright yellow wall behind, "
              "3D render",
    "e3_023": "his bare arm lifted high, his hand holding a white glass bottle, pale evening sky behind, 3D render",
    "e3_025": "his arm in a blue T-shirt lifted high, his hand holding the string of a purple balloon floating above, "
              "dark hills behind, 3D render",
    "e3_026": "his bare arm reaching out in front of him, his hand holding a purple mug, blue T-shirt behind, 3D render",
    "e3_027": "his arm in a dark green jacket sleeve reaching out beside him, his hand holding a tall lit white candle, "
              "painted wall behind, 3D render",
    "e3_032": "her bare arm reaching out, her hand holding a closed brown book, tall windows behind, 3D render",
    "e3_033": "his bare arm lifted high, his hand holding a blue glass bottle, cloudy sky behind, 3D render",
    "e3_034": "his arm in a dark grey suit sleeve held low, his hand holding a tall lit white candle, grass and trees "
              "behind, 3D render",
    "e3_039": "her arm in a dark blue shirt sleeve lifted, her hand holding a green mug, a striped shirt behind, 3D render",
    "e3_042": "his bare arm lifted, his hand holding a black microphone, white T-shirt and snowy trees behind, 3D render",
    "e3_045": "her arm in a striped shirt sleeve lifted, her hand holding an open purple umbrella over her head, warm "
              "yellow wall behind, 3D render",
    "e3_049": "her arm in a dark striped shirt sleeve lifted, her hand holding an open black umbrella over her head, "
              "brown rocks behind, 3D render",
    "e3_050": "his arm in a dark jacket sleeve lifted high, his hand holding an open brown umbrella overhead, snowy "
              "street behind, 3D render",
}


def train_prompt(cid):
    """The sentence of bench/e1b_gen.py `finish` (pack clothes: no garment clause), with the image's own medium."""
    side, pose, obj, medium = TRAIN[cid]
    if side is None:
        return f"the person's arms {pose}, the hands gripping {obj}, {medium}"
    return f"the person's {side} arm {pose}, the hand gripping {obj}, {medium}"


# ------------------------------------------------------------------ the measure ---
def survival(src, out, m):
    """Correlation of the brightness gradients of output and source over mask m (grown 3 px), or None if too small.
    1 = the source's edges are still there; near 0 = something else was drawn."""
    if m.sum() < MIN_PX:
        return None
    m = E.disk_dilate(m, 3)
    g = lambda a: np.stack(np.gradient(a.astype(float).mean(-1)), -1)[m].reshape(-1)  # noqa: E731
    a, b = g(src), g(out)
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def rgb(p):
    from PIL import Image  # noqa: PLC0415
    return np.asarray(Image.open(p).convert("RGB"))


def scene(i):
    d = D.E3 / "scenes" / i
    t = np.load(d / "after_masks.npz")
    m = D.visible(d, json.loads((d / "scene.json").read_text())) & ~E.disk_dilate(t["arm"] | t["obj"], CLEAR_PX)
    return rgb(d / "source.png"), m, d


def e1_case(c):
    from PIL import Image  # noqa: PLC0415
    lay = {k: np.asarray(Image.open(E.OUT / "layers_y" / f"{E.stem(c)}_{k}.png").convert("L")) > 127
           for k in ("old", "new", "obj")}
    return rgb(c["image"]), lay["old"] & ~E.disk_dilate(lay["new"] | lay["obj"], CLEAR_PX)


def calibrate(a=None):
    """The measure on known answers: true targets, outputs whose old arm Claude saw kept / cleared (unblinded), E1k."""
    kept = {"e3_003", "e3_012", "e3_017", "e3_023", "e3_025", "e3_026", "e3_027", "e3_033", "e3_049", "e3_050"}
    rows = {"target": [], "LoRA outputs (cleared)": [], "base, old arm kept": [], "base, old arm cleared": []}
    for i in RENDER_E1_STYLE:
        src, m, d = scene(i)
        rows["target"].append(survival(src, rgb(d / "target.png"), m))
        rows["LoRA outputs (cleared)"] += [survival(src, rgb(D.E3 / "out" / f"{i}_{x}.png"), m) for x in ("OL", "OD", "OR")]
        rows["base, old arm kept" if i in kept else "base, old arm cleared"].append(
            survival(src, rgb(D.E3 / "out" / f"{i}_OB.png"), m))
    for k, v in rows.items():
        print(f"{k:26s} n={len(v):2d}  copied {sum(x >= COPY_T for x in v):2d}  max {max(v):.2f}  min {min(v):.2f}")
    base = {}
    for c in E.load_cases():
        src, m = e1_case(c)
        base[c["id"]] = survival(src, rgb(E.OUT / "out_e1y_constr" / f"{E.stem(c)}_recipe.png"), m)
    n = [k for k, v in base.items() if v is not None]
    print(f"part E baseline (Cy): {sum(base[k] >= COPY_T for k in n)} of {len(n)} measurable cases copied")
    n = [k for k in n if in_count(k)]
    print(f"  in the count: {sum(base[k] >= COPY_T for k in n)} of {len(n)}:", [k for k in n if base[k] >= COPY_T])
    return base


# ------------------------------------------------------------------ generation (GPU) ---
def logged(path, test):
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if test(r):
            return r
    raise SystemExit(f"no matching record in {path}")


def generate(a):
    from PIL import Image  # noqa: PLC0415

    import render_adapter as ra  # noqa: PLC0415
    from e3_editor import lora_sha  # noqa: PLC0415
    from map_lora import is_gated  # noqa: PLC0415
    if not a.lora or is_gated(a.lora) or ra.is_e1r(a.lora) or ra.is_adapter(a.lora):
        raise SystemExit("--generate needs --lora <the E1b map LoRA>")
    ol = logged(D.E3 / "generate.jsonl", lambda r: r.get("arm") == "OL" and "settings" in r)["settings"]
    cy = logged(E.OUT / "generate_e1y_constr.jsonl", lambda r: "settings" in r)["settings"]
    if lora_sha(a.lora) != ol["lora_sha"]:
        raise SystemExit(f"{a.lora} is not the LoRA behind OL ({ol['lora_sha']})")
    same = ("steps", "guidance", "strength", "seed", "feather")
    if {k: ol[k] for k in same} != {k: cy[k] for k in same}:
        raise SystemExit("OL and Cy were made with different settings")
    s = dict(ol, repo=a.repo or ol["repo"], lora=a.lora)
    cases = {c["id"]: c for c in E.load_cases()}
    prompts = json.loads((E.OUT / "prompts.json").read_text())
    pipe = E.load_pipe(s["repo"], a.offload)
    pipe.load_lora_weights(a.lora)
    for d in (OUT / "render", OUT / "check", E_OUT):
        d.mkdir(parents=True, exist_ok=True)
    log = (OUT / "generate.jsonl").open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]

    def run(part, i, prompt, path):
        if part == "R":                                          # as e3_editor.py, arm OL
            d = D.E3 / "scenes" / i
            src, R, ref = rgb(d / "source.png"), np.asarray(Image.open(d / "R_O.png")) >= 128, rgb(d / "map_O.png")
            win = E.crop_window([R], R.shape)
        else:                                                    # as e1_inpaint.generate_e1y, arm Cy
            src = rgb(cases[i]["image"])
            R, win, lay = E.e1y_inputs(cases[i], "e1y_constr", src)
            ref = E.layout_map(src, R, lay)
        img = E.inpaint(pipe, src, R, win, prompt + E.MAP_SUFFIX, s["steps"], s["guidance"], ref_map=ref)
        Image.fromarray(img).save(path)
        log.write(json.dumps({"part": part, "id": i, "prompt": prompt, "settings": s, "window": [int(v) for v in win],
                              "path": str(path), "script_sha": me}) + "\n")
        log.flush()
        return img, R

    # repeat one logged output per part with its own wording: the machine must still give the same picture
    old = json.loads((D.E3 / "scenes" / "e3_017" / "scene.json").read_text())["e1b_prompt"]
    for part, i, p, ref in (("R", "e3_017", old, D.E3 / "out" / "e3_017_OL.png"),
                            ("E", "T-kon1-tea", E.prompt_for(prompts, "T-kon1-tea", "recipe"),
                             E.OUT / "out_e1y_constr" / f"{E.stem(cases['T-kon1-tea'])}_recipe.png")):
        img, R = run(part, i, p, OUT / "check" / f"{i}.png")
        diff = float(np.abs(img.astype(int) - rgb(ref).astype(int)).mean(-1)[R].mean())
        print(f"check {i}: mean difference from the logged output inside R = {diff:.2f} (limit {CHECK_LIMIT})")
        if diff > CHECK_LIMIT:
            raise SystemExit("this machine no longer reproduces the logged output: the comparison would not be fair")
    todo = [("R", i, p, OUT / "render" / f"{i}.png") for i, p in RENDER_E1_STYLE.items()]
    todo += [("E", i, train_prompt(i), E_OUT / f"{E.stem(cases[i])}_recipe.png") for i in TRAIN]
    for part, i, p, path in todo:
        if not path.exists():
            run(part, i, p, path)
            print(f"  {part} {i}: done")


# ------------------------------------------------------------------ scoring ---
def reading_r(k, n):
    """k = scenes where E1-style wording leaves the old arm copied and training wording did not, less the reverse."""
    if k >= 5:
        return "WORDING MATTERS on renders: E1-style wording alone brings old arms back"
    if k <= 1:
        return "WORDING DOES NOT MATTER on renders: removal survives E1-style wording"
    return "UNCLEAR on renders"


def sheet(rows, path):
    """rows: [(label, [image, ...])]; crops are made by the caller. Six rows per file."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    ims = []
    for label, tiles in rows:
        h = 300
        t = [Image.fromarray(q).resize((max(1, int(q.shape[1] * h / q.shape[0])), h)) for q in tiles]
        o = Image.new("RGB", (max(420, sum(q.width + 4 for q in t)), h + 14), "white")
        ImageDraw.Draw(o).text((2, 1), label, fill=(0, 0, 0))
        x = 0
        for q in t:
            o.paste(q, (x, 14))
            x += q.width + 4
        ims.append(o)
    for k in range(0, len(ims), 6):
        g = ims[k:k + 6]
        o = Image.new("RGB", (max(q.width for q in g), sum(q.height for q in g)), "white")
        y = 0
        for q in g:
            o.paste(q, (0, y))
            y += q.height
        o.save(OUT / f"{path}_{k // 6 + 1}.png")


def in_count(cid):
    return cid not in MASK_OFF and TRAIN[cid][0] is not None


def score(a):
    from PIL import Image  # noqa: PLC0415
    OUT.mkdir(parents=True, exist_ok=True)
    r, rows = [], []
    for i in RENDER_E1_STYLE:
        src, m, d = scene(i)
        x, y = rgb(D.E3 / "out" / f"{i}_OL.png"), rgb(OUT / "render" / f"{i}.png")
        r.append((i, survival(src, x, m), survival(src, y, m)))
        x0, y0, x1, y1 = E.crop_window([np.asarray(Image.open(d / "R_O.png")) >= 128], m.shape)
        rows.append((f"{i}  source | map | training wording {r[-1][1]:.2f} | E1-style wording {r[-1][2]:.2f} | target",
                     [q[y0:y1, x0:x1] for q in (src, rgb(d / "map_O.png"), x, y, rgb(d / "target.png"))]))
    sheet(rows, "sheet_R")
    b = sum(y >= COPY_T > x for _, x, y in r)
    c = sum(x >= COPY_T > y for _, x, y in r)
    print("part R (renders): id, training wording, E1-style wording")
    for q in r:
        print("  %s  %.2f  %.2f" % q)
    print(f"copied: training {sum(x >= COPY_T for _, x, _ in r)}/{len(r)}, E1-style {sum(y >= COPY_T for *_, y in r)}/{len(r)}"
          f"; b={b}, c={c}, p={E.sign_p(b, c):.3f}\nreading R: {reading_r(b - c, len(r))}\n")
    e, rows = [], []
    for cc in E.load_cases():
        src, m = e1_case(cc)
        x, y = (rgb(E.OUT / d / f"{E.stem(cc)}_recipe.png") for d in ("out_e1y_constr", "out_prompt_train"))
        f = [survival(src, q, m) for q in (x, y)]
        kind = "count" if in_count(cc["id"]) else "two arms" if TRAIN[cc["id"]][0] is None else "mask off"
        if f[0] is not None:
            e.append((cc["id"], *f, kind))
        x0, y0, x1, y1 = json.loads((E.OUT / "regions_y.json").read_text())[cc["id"]]["window"]
        val = "no old arm" if f[0] is None else f"{f[0]:.2f} -> {f[1]:.2f} ({kind})"
        rows.append((f"{cc['id']}  source | E1 wording | training wording   {val}", [q[y0:y1, x0:x1] for q in (src, x, y)]))
    sheet(rows, "sheet_E")
    n = [q for q in e if q[3] == "count"]
    b = sum(x >= COPY_T > y for _, x, y, _ in n)
    c = sum(y >= COPY_T > x for _, x, y, _ in n)
    p = E.sign_p(b, c)
    print("part E (E1 images): id, E1 wording, training wording, counted?")
    for q in e:
        print("  %-22s %.2f  %.2f  %s" % q)
    print(f"counted cases {len(n)}: copied with E1 wording {sum(q[1] >= COPY_T for q in n)}, with training wording "
          f"{sum(q[2] >= COPY_T for q in n)}; repaired b={b}, broken c={c}, one-sided sign p={p:.3f}")
    print("reading E:", reading_e(b, c))
    print(f"look at {OUT}/sheet_R_*.png and sheet_E_*.png before recording either reading")
    (OUT / "score.json").write_text(json.dumps({"R": r, "E": e, "b": b, "c": c, "p": p}, indent=1))


def reading_e(b, c):
    if E.sign_p(b, c) <= 0.05 and b > c:
        return "PASS on the automatic measure -> run --panels: the wording is adopted only if the blind guards hold"
    return "KILL: training wording does not clear old arms on the E1 images. No panels, no more wording variants"


def panels(a):
    s = json.loads((OUT / "score.json").read_text())
    if not reading_e(s["b"], s["c"]).startswith("PASS"):
        raise SystemExit("part E did not pass: no sitting")
    E.panels_three(PANEL_ARMS, E.SHUFFLE_SEED + PANEL_SEED, PANEL_DIR,
                   extra=f"`degraded` includes {E.E1R_DEGRADED} (the E1d review's standard); ")


def reading_panels(count):
    """count: {field: (W0, W1)}."""
    bad = [k for k in GUARDS if count[k][1] - count[k][0] > E.E1D_WITHIN_MARGIN]
    if count["kept"][1] >= count["kept"][0]:
        bad.append("kept (must fall)")
    return ("ADOPT training wording for the fresh photos" if not bad else f"DO NOT ADOPT: {', '.join(bad)}")


def score_panels(a):
    d = E.OUT / PANEL_DIR
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    if any(e["verdict"] not in E.VERDICTS or e["limb"] not in E.LIMBS for e in led.values()):
        raise SystemExit("some panels lack a valid verdict / limb")
    by = {"W0": [], "W1": []}
    for k in json.loads((d / "key.json").read_text()):
        by[k["arm"]].append(led[k["panel"]])
    f = {k: (lambda e, k=k: e["verdict"] == k) for k in GUARDS}
    f["removed"] = lambda e: e["limb"] == "removed"
    f["map colour"] = lambda e: "map colour" in (e.get("notes") or "").lower()
    f["kept"] = lambda e: E.e1k_kept(e["verdict"], e["limb"])
    f["edit-right"] = lambda e: e["verdict"] in E.EDIT_OK
    f["clean"] = lambda e: E.e1d_clean(e["verdict"], e["limb"])
    count = {k: tuple(sum(bool(g(e)) for e in by[w]) for w in ("W0", "W1")) for k, g in f.items()}
    for k, v in count.items():
        print(f"{k:12s} E1 wording {v[0]:2d}/30   training wording {v[1]:2d}/30")
    print("reading:", reading_panels(count))


def self_test():
    import e1b_gen as G  # noqa: PLC0415
    ids = {c["id"] for c in E.load_cases()}
    assert set(TRAIN) == ids, "one training-style prompt per E1 case"
    assert all(v[1] in G.POSE_WORDS.values() for v in TRAIN.values()), "only pose words the LoRA was trained on"
    # the template reproduces the generator's own sentence
    sc = json.loads((D.E3 / "scenes" / "e3_017" / "scene.json").read_text())
    TRAIN["_"] = ("left", RAISE, "a red ball", "3D render")
    assert train_prompt("_") == sc["e1b_prompt"], (train_prompt("_"), sc["e1b_prompt"])
    del TRAIN["_"]
    moves = {i for i in json.loads((D.E3 / "cases.json").read_text())["ids"]
             if json.loads((D.E3 / "scenes" / i / "scene.json").read_text())["repose"]}
    assert set(RENDER_E1_STYLE) == moves - {"e3_006"}, "every moving scene but 006, whose old arm is hidden"
    for i, p in RENDER_E1_STYLE.items():
        assert "the person's" not in p and "gripping" not in p and not any(w in p for w in G.POSE_WORDS.values()), i
        assert p.endswith("3D render") and scene(i)[1].sum() >= MIN_PX, i
    assert sum(in_count(i) for i in TRAIN) == 24 and not in_count("T-alps6-guitar") and in_count("T-kon1-tea")
    rng = np.random.default_rng(0)
    src = rng.integers(0, 255, (60, 60, 3)).astype(np.uint8)
    m = np.zeros((60, 60), bool)
    m[20:40, 20:40] = True
    other = rng.integers(0, 255, (60, 60, 3)).astype(np.uint8)
    assert survival(src, src, m) > 0.99 and abs(survival(src, other, m)) < 0.2
    assert survival(src, (src * 0.6 + 40).astype(np.uint8), m) > 0.95, "a recoloured copy is still a copy"
    assert survival(src, src, np.zeros_like(m)) is None
    assert reading_e(5, 0).startswith("PASS") and reading_e(4, 0).startswith("KILL") and reading_e(6, 1).startswith("KILL")
    assert reading_e(7, 1).startswith("PASS") and reading_e(0, 0).startswith("KILL")
    assert reading_r(5, 18).startswith("WORDING M") and reading_r(1, 18).startswith("WORDING D") and "UNC" in reading_r(3, 18)
    ok = {k: (5, 5) for k in GUARDS} | {"kept": (10, 5)}
    assert reading_panels(ok).startswith("ADOPT") and "degraded" in reading_panels(ok | {"degraded": (5, 9)})
    assert "kept" in reading_panels(ok | {"kept": (10, 10)})
    print("prompt_test self-test OK")


def main():
    ap = argparse.ArgumentParser()
    for f in ("self-test", "calibrate", "generate", "score", "panels", "score-panels", "offload"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--lora")
    ap.add_argument("--repo", help="default: the snapshot logged with OL")
    a = ap.parse_args()
    for f, fn in (("self_test", lambda _: self_test()), ("calibrate", calibrate), ("generate", generate), ("score", score),
                  ("panels", panels), ("score_panels", score_panels)):
        if getattr(a, f):
            return fn(a)
    ap.print_help()


if __name__ == "__main__":
    main()
