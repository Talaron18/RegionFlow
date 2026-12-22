"""Fresh baseline and Xo (MODERN_BASE_EVAL "Fresh baseline and Xo", registered 2026-12-23): 60 moves + 20 controls.
  C  : E1b LoRA, grey draft, nothing hidden      Xo : the same, source cells touching the `old` mask hidden (E1k)

    python bench/fresh_run.py --self-test
    python bench/fresh_run.py --footprint                             # CPU: what Xo hides, incl. protected areas
    python bench/fresh_run.py --freeze --wording train|e1             # CPU, once: prompts, inputs, masks, settings
    python bench/fresh_run.py --generate --lora /data/lora/e1b        # GPU: 1 check + 160 images
    python bench/fresh_run.py --panels                                # 160 blind panels
    python bench/fresh_run.py --score
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafts as D  # noqa: E402
import e1_inpaint as E  # noqa: E402
import fresh_drafts as F  # noqa: E402
import fresh_prompts as FP  # noqa: E402

OUT = Path("runs/fresh/run")
FREEZE = OUT / "freeze.json"
ARMS = ("C", "Xo")
SEED_PANELS = 20261224
CHECK_LIMIT = 2.0
LABELS = ("old_remains", "literal_tracing", "degraded", "identity", "extra_limb", "detached", "wrong_owner", "no_object",
          "map_colour", "pose_success", "deleted", "clean")
HARM = ("degraded", "identity", "extra_limb", "detached", "wrong_owner", "no_object", "map_colour", "pose_fail")
GATE, HARM_MAX, DELETED_MAX = 19, 6, 1


def load():
    cases = json.loads((F.ROOT / "cases.json").read_text())["cases"]
    specs = json.loads(F.SPECS.read_text())
    miss = [c["id"] for c in cases if c["id"] not in specs or c["id"] not in FP.P]
    if miss:
        raise SystemExit(f"no draft or prompt: {miss}")
    return cases, specs


def used():
    """What E.inpaint really uses: these are module constants there, not arguments."""
    return {"strength": E.STRENGTH, "seed": E.SEED, "feather": E.FEATHER, "model_area": E.MODEL_AREA, "suffix": E.MAP_SUFFIX}


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def window(m):
    return tuple(int(v) for v in E.crop_window([m["R"]], m["R"].shape))


def hidden(m, win, arm):
    from e1k_isolate import cells_for  # noqa: PLC0415
    from flux2_klein_model import model_size  # noqa: PLC0415
    wh = model_size(win[2] - win[0], win[3] - win[1], area=E.MODEL_AREA)
    return cells_for(m["old"] if arm == "Xo" else np.zeros_like(m["old"]), win, wh), cells_for(m["keep"], win, wh)


def digest(cases, specs, wording):
    """What a run depends on. Masks are hashed as built here, so a changed library or rule shows up too."""
    out = {}
    for c in cases:
        m = F.build(c, specs[c["id"]])
        h = hashlib.sha256(Path(c["image"]).read_bytes())      # the file: decoded JPEG pixels can differ by library
        for k in ("old", "new", "obj", "R", "keep"):
            h.update(np.packbits(m[k]).tobytes())
        out[c["id"]] = {"inputs": h.hexdigest()[:16], "window": window(m),
                        "prompt": FP.prompt(c["id"], specs[c["id"]]["obj"]["kind"], wording)}
    return out


def freeze(a):
    if FREEZE.exists():
        raise SystemExit(f"{FREEZE} exists: the inputs are frozen")
    if a.wording not in ("train", "e1"):
        raise SystemExit("--freeze needs --wording train or e1 (decided by the prompt test)")
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the frozen drawing rule changed")
    cases, specs = load()
    ol = json.loads(next(x for x in (D.E3 / "generate.jsonl").read_text().splitlines() if '"arm": "OL"' in x))["settings"]
    bad = [k for k in ("strength", "seed", "feather") if ol[k] != used()[k]]
    if bad:
        raise SystemExit(f"the code no longer uses the logged OL settings: {bad}")
    OUT.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text(json.dumps({"wording": a.wording, "rule_sha": D.RULE_SHA, "settings": {**{k: ol[k] for k in ("steps", "guidance", "lora_sha")}, **used()},
                                  "repo": ol["repo"], "cases": digest(cases, specs, a.wording)}, indent=1))
    print(f"{len(cases)} inputs frozen with '{a.wording}' prompts -> {FREEZE}")


def frozen():
    if not FREEZE.exists():
        raise SystemExit("not frozen yet: --freeze first")
    z = json.loads(FREEZE.read_text())
    cases, specs = load()
    now = json.loads(json.dumps(digest(cases, specs, z["wording"])))
    diff = [k for k, v in used().items() if z["settings"].get(k) != v]
    if diff:
        raise SystemExit(f"the code uses other settings than the frozen ones: {diff}")
    bad = [i for i in set(now) | set(z["cases"]) if now.get(i) != z["cases"].get(i)]
    if bad or D.rule_sha() != z["rule_sha"]:
        raise SystemExit(f"changed since the freeze: {sorted(bad)[:8]} ({len(bad)})")
    return z, cases, specs


def footprint(a=None):
    cases, specs = load()
    rows = {}
    for c in cases:
        m = F.build(c, specs[c["id"]])
        x, k = hidden(m, window(m), "Xo")
        rows[c["id"]] = {"hidden": int(x.sum()), "of": int(x.size), "share": round(float(x.mean()), 3),
                         "protected_cells": int(k.sum()), "hidden_protected": int((x & k).sum()),
                         "yellow_empty": not m["y"].any()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "footprint.json").write_text(json.dumps(rows, indent=1))
    for g in "MS":
        r = [v for i, v in rows.items() if i[0] == g]
        print(f"{g}: hidden cells, share of the window: median {np.median([v['share'] for v in r]):.3f}, "
              f"max {max(v['share'] for v in r):.3f}; none hidden: {sum(v['hidden'] == 0 for v in r)}")
    print("hidden cells that also touch a protected area:",
          {i: f"{v['hidden_protected']}/{v['hidden']}" for i, v in rows.items() if v["hidden_protected"]})


def logged(z, cases):
    """{(id, arm): record}, last one wins. Stops if a saved image does not belong to this freeze or was changed."""
    f, fz = OUT / "generate.jsonl", sha(FREEZE.read_bytes())
    recs = {(e["id"], e["arm"]): e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = []
    for c in cases:
        for arm in ARMS:
            p, e = OUT / arm / f"{c['id']}.png", recs.get((c["id"], arm))
            if p.exists() and (e is None or e["freeze"] != fz or e["png"] != sha(p.read_bytes())):
                bad.append(str(p))
    if bad:
        raise SystemExit(f"saved images without a matching log entry: {bad[:4]} ({len(bad)}). Look at them, move them away, rerun")
    return recs


def generate(a):
    from PIL import Image  # noqa: PLC0415

    import e1k_isolate  # noqa: PLC0415
    import render_adapter as ra  # noqa: PLC0415
    from e3_editor import lora_sha  # noqa: PLC0415
    from map_lora import is_gated  # noqa: PLC0415
    z, cases, specs = frozen()
    s = z["settings"]
    if not a.lora or is_gated(a.lora) or ra.is_e1r(a.lora) or ra.is_adapter(a.lora) or lora_sha(a.lora) != s["lora_sha"]:
        raise SystemExit(f"--generate needs --lora <the E1b map LoRA, sha {s['lora_sha']}>")
    repo = a.repo or z["repo"]
    if Path(repo).name != Path(z["repo"]).name:
        raise SystemExit(f"other base model: {Path(repo).name}, frozen {Path(z['repo']).name}")
    logged(z, cases)
    pipe = E.load_pipe(repo, a.offload)
    pipe.load_lora_weights(a.lora)
    st = e1k_isolate.install(pipe.transformer)
    blocks = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    want = 2 * s["steps"] * blocks                             # base model: CFG, two passes

    def run(src, R, win, prompt, ref, cells):
        st.set_cells(cells)
        img = E.inpaint(pipe, src, R, win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=ref)
        if st.calls != want:
            raise SystemExit(f"mask applied in {st.calls} attention calls, expected {want}")
        return img

    # this machine must still give E1k's open output
    c = next(x for x in E.load_cases() if x["id"] == "T-kon1-tea")
    src = np.asarray(Image.open(c["image"]).convert("RGB"))
    R, win, lay = E.e1y_inputs(c, "e1y_constr", src)
    p = E.prompt_for(json.loads((E.OUT / "prompts.json").read_text()), c["id"], "recipe")
    img = run(src, R, win, p, E.layout_map(src, R, lay), E.e1k_cells(c, "O", R, win))
    ref = np.asarray(Image.open(E.OUT / "out_e1k_open" / f"{E.stem(c)}_recipe.png").convert("RGB"))
    diff = float(np.abs(img.astype(int) - ref.astype(int)).mean(-1)[R].mean())
    print(f"check: mean difference from the logged E1k output inside R = {diff:.2f} (limit {CHECK_LIMIT})")
    if diff > CHECK_LIMIT:
        raise SystemExit("this machine no longer reproduces the logged output")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    log = (OUT / "generate.jsonl").open("a")
    for c in cases:
        m, win = None, tuple(z["cases"][c["id"]]["window"])
        for arm in ARMS:
            path = OUT / arm / f"{c['id']}.png"
            if path.exists():
                continue
            m = m or F.build(c, specs[c["id"]])
            path.parent.mkdir(parents=True, exist_ok=True)
            x, k = hidden(m, win, arm)
            buf = io.BytesIO()
            Image.fromarray(run(m["src"], m["R"], win, z["cases"][c["id"]]["prompt"], m["grey"], x)).save(buf, "PNG")
            log.write(json.dumps({"id": c["id"], "arm": arm, "prompt": z["cases"][c["id"]]["prompt"], "settings": s,
                                  "hidden": int(x.sum()), "hidden_protected": int((x & k).sum()), "window": win,
                                  "script_sha": me, "repo": repo, "freeze": sha(FREEZE.read_bytes()),
                                  "png": sha(buf.getvalue())}) + "\n")
            log.flush()
            path.write_bytes(buf.getvalue())                   # after the log line, so no image exists without one
            print(f"  {c['id']} {arm}: done")


def panels(a):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    z, cases, specs = frozen()
    d = OUT / "blind"
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    items = [(c, arm) for c in cases for arm in ARMS]
    miss = [f"{c['id']} {arm}" for c, arm in items if not (OUT / arm / f"{c['id']}.png").exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    logged(z, cases)
    random.Random(SEED_PANELS).shuffle(items)
    d.mkdir(parents=True, exist_ok=True)
    led, key = [], []
    for n, (c, arm) in enumerate(items):
        m, pid = F.build(c, specs[c["id"]]), f"panel_{n:04d}"
        out = np.asarray(Image.open(OUT / arm / f"{c['id']}.png").convert("RGB"))
        if out.shape != m["src"].shape or (out[~m["R"]] != m["src"][~m["R"]]).any():
            raise SystemExit(f"{c['id']}: an output differs from its source outside R")
        x0, y0, x1, y1 = z["cases"][c["id"]]["window"]
        o = m["src"].copy()
        o[m["old"] & E.disk_dilate(~m["old"], 1)] = (255, 220, 0)
        rows = [[m["src"], out], [q[y0:y1, x0:x1] for q in (m["src"], o, m["grey"], out)]]
        ims = []
        for r, h in zip(rows, (520, 620)):
            t = [Image.fromarray(q).resize((max(1, int(q.shape[1] * h / q.shape[0])), h)) for q in r]
            im = Image.new("RGB", (sum(q.width + 6 for q in t), h), "white")
            x = 0
            for q in t:
                im.paste(q, (x, 0))
                x += q.width + 6
            ims.append(im)
        task = f"{c['target']} -> {FP.OBJ[specs[c['id']]['obj']['kind']]}, {FP.P[c['id']][1]}"
        im = Image.new("RGB", (max(q.width for q in ims), sum(q.height for q in ims) + 40), "white")
        ImageDraw.Draw(im).text((4, 4), f"{pid}   {task}\nsource, output | crop: source, old outline, draft, output", fill=(0, 0, 0))
        im.paste(ims[0], (0, 34))
        im.paste(ims[1], (0, 40 + ims[0].height))
        im.save(d / f"{pid}.jpg", quality=92)
        led.append({"panel": pid, "group": c["group"], "task": task, **{k: None for k in LABELS}, "notes": ""})
        key.append({"panel": pid, "id": c["id"], "arm": arm})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(led)} panels -> {d}. true / false for every label; `deleted` matters for the controls. Do not open key.json, C/ or Xo/")


def tally(rows):
    """rows: {(id, arm): labels}. The registered numbers."""
    ids = sorted({i for i, _ in rows})
    mv, st = [i for i in ids if i[0] == "M"], [i for i in ids if i[0] == "S"]
    lab = lambda i, a, k: (not rows[i, a]["pose_success"]) if k == "pose_fail" else bool(rows[i, a][k])  # noqa: E731
    n = lambda k, a, s=mv: sum(lab(i, a, k) for i in s)  # noqa: E731
    t = {"K": n("old_remains", "C"), "b": sum(lab(i, "C", "old_remains") and not lab(i, "Xo", "old_remains") for i in mv),
         "c": sum(lab(i, "Xo", "old_remains") and not lab(i, "C", "old_remains") for i in mv),
         "tracing": n("literal_tracing", "C"), "moves": {k: (n(k, "C"), n(k, "Xo")) for k in ("old_remains", "literal_tracing",
                                                                                        *HARM, "clean")},
         "deleted": (n("deleted", "C", st), n("deleted", "Xo", st)),
         "clean_gained": sum(lab(i, "Xo", "clean") and not lab(i, "C", "clean") for i in mv),
         "clean_lost": sum(lab(i, "C", "clean") and not lab(i, "Xo", "clean") for i in mv)}
    t["p"] = E.sign_p(t["b"], t["c"])
    return t


def reading(t):
    """(Xo, yellow, training) by the registered table."""
    K, ok = t["K"], t["p"] <= 0.05 and t["b"] > t["c"] and 2 * (t["b"] - t["c"]) >= t["K"]
    bad = [k for k in HARM if t["moves"][k][1] - t["moves"][k][0] > HARM_MAX]
    bad += ["deleted"] if t["deleted"][1] - t["deleted"][0] > DELETED_MAX else []
    bad += ["clean"] if t["moves"]["clean"][1] < t["moves"]["clean"][0] else []
    if K < 5:
        xo = "UNDECIDED: fewer than 5 kept arms, no pass is possible; the line stops"
    elif not ok:
        xo = "NO PASS: Xo dropped, no variants" + (" (limited power)" if K < GATE else "")
    else:
        xo = "ADOPTED" if not bad else f"PASS BUT NOT ADOPTED: {', '.join(bad)}"
    yellow = "not trained" if xo == "ADOPTED" or K < GATE else "possible"
    tr = t["tracing"] >= GATE
    if tr or yellow == "possible":
        train = "OPEN: " + ("coarse drafts" if tr else "") + (" + " if tr and yellow == "possible" else "") + \
            ("yellow label" if yellow == "possible" else "")
    else:
        train = "CLOSED: too few failures to measure a gain; Route 3 is the main line"
    return xo, yellow, train


def coverage(led, key, ids):
    """Every photo x arm exactly once, every panel exactly once in both files."""
    a, b = [e["panel"] for e in led], [k["panel"] for k in key]
    pairs = [(k["id"], k["arm"]) for k in key]
    if len(set(a)) != len(a) or len(set(b)) != len(b) or set(a) != set(b):
        raise SystemExit("ledger and key do not hold the same panels, each once")
    if len(set(pairs)) != len(pairs) or set(pairs) != {(i, x) for i in ids for x in ARMS}:
        raise SystemExit("the key does not hold every photo and arm exactly once")


def score(a):
    d = OUT / "blind"
    rows, key = json.loads((d / "ledger.json").read_text()), json.loads((d / "key.json").read_text())
    coverage(rows, key, [c["id"] for c in load()[0]])
    led = {e["panel"]: e for e in rows}
    bad = [p for p, e in led.items() if any(not isinstance(e[k], bool) for k in LABELS)]
    if bad:
        raise SystemExit(f"labels missing in {len(bad)} panels: {bad[:4]}")
    rows = {(k["id"], k["arm"]): led[k["panel"]] for k in key}
    t = tally(rows)
    print(json.dumps(t, indent=1))
    for k, v in zip(("Xo", "yellow", "training"), reading(t)):
        print(f"{k}: {v}")
    if t["moves"]["degraded"][0] >= 30:
        print("half or more of C is degraded: Route 3 is the main line whatever the gate says (map_design.md section 8)")
    (OUT / "score.json").write_text(json.dumps({"tally": t, "reading": reading(t)}, indent=1))


def self_test():
    cases, specs = load()
    assert len(cases) == 80 and sum(c["group"] == "move" for c in cases) == 60 and set(FP.P) == {c["id"] for c in cases}
    for i, s in specs.items():
        for w in ("train", "e1"):
            p = FP.prompt(i, s["obj"]["kind"], w)
            assert p.endswith(", photo") and "  " not in p, p
    c = next(x for x in cases if x["id"] == "M010")
    m = F.build(c, specs["M010"])
    win = window(m)
    x, _ = hidden(m, win, "Xo")
    o, _ = hidden(m, win, "C")
    assert not o.any() and 0 < x.mean() < 0.5
    base = {k: False for k in LABELS} | {"pose_success": True}
    rows = {(f"{g}{n:03d}", a): dict(base) for g, k in (("M", 60), ("S", 20)) for n in range(k) for a in ARMS}
    f = lambda: reading(tally(rows))  # noqa: E731
    assert f()[0].startswith("UNDECIDED") and f()[2].startswith("CLOSED")
    for n in range(20):
        rows[f"M{n:03d}", "C"]["old_remains"] = True
    assert f()[0] == "ADOPTED" and f()[1] == "not trained" and f()[2].startswith("CLOSED")
    for n in range(7):
        rows[f"M{n:03d}", "Xo"]["pose_success"] = False
    assert "pose_fail" in f()[0] and f()[1] == "possible" and "yellow" in f()[2]
    for n in range(7):
        rows[f"M{n:03d}", "Xo"]["pose_success"] = True
    rows["M030", "C"]["clean"] = True
    assert f()[0].endswith("clean")
    rows["M030", "Xo"]["clean"] = True
    for n in range(12):
        rows[f"M{n:03d}", "Xo"]["old_remains"] = True        # 8 of 20 repaired: p = .004 but less than half
    assert tally(rows)["p"] < 0.05 and f()[0].startswith("NO PASS")
    for n in range(19):
        rows[f"M{n + 30:03d}", "C"]["literal_tracing"] = True
    assert "coarse drafts + yellow" in f()[2]
    rows = {k: dict(base) for k in rows}
    for n in range(5):
        rows[f"M{n:03d}", "C"]["old_remains"] = True
    assert f()[0] == "ADOPTED" and f()[1] == "not trained"
    rows["S000", "Xo"]["deleted"] = rows["S001", "Xo"]["deleted"] = True
    assert "deleted" in f()[0]
    key = [{"panel": f"p{n}", "id": i, "arm": x} for n, (i, x) in enumerate(rows)]
    led, ids = [{"panel": k["panel"]} for k in key], {i for i, _ in rows}
    coverage(led, key, ids)
    for x, y in ((led[:-1] + led[:1], key), (led[:-1], key[:-1]), (led, key[:-1] + [{**key[0], "panel": key[-1]["panel"]}])):
        try:
            coverage(x, y, ids)
        except SystemExit:
            continue
        raise AssertionError("coverage let a bad sitting through")
    print("fresh_run self-test OK")


def main():
    ap = argparse.ArgumentParser()
    for f in ("self-test", "footprint", "freeze", "generate", "panels", "score", "offload"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--wording", choices=("train", "e1"))
    ap.add_argument("--lora")
    ap.add_argument("--repo", help="default: the snapshot logged with OL")
    a = ap.parse_args()
    for f, fn in (("self_test", lambda _: self_test()), ("footprint", footprint), ("freeze", freeze), ("generate", generate),
                  ("panels", panels), ("score", score)):
        if getattr(a, f):
            return fn(a)
    ap.print_help()


if __name__ == "__main__":
    main()
