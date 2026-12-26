"""Combined step test (MODERN_BASE_EVAL "Combined step test"): both settings that passed the step split, together. E1b LoRA, no
training. Everything else equals the fresh run: draft, R, crop, prompt, seed, settings. All 60 moves.
     C   nothing hidden, LoRA in all steps (stored)
     B   old arm hidden in steps 1-5, LoRA in steps 1-10, then the base model alone sees everything

    python bench/combo_test.py --self-test
    python bench/combo_test.py --freeze                               # CPU, once
    python bench/combo_test.py --generate --lora /data/lora/e1b       # GPU: 3 checks + 60 images; safe to run again
    python bench/combo_test.py --panels                               # blind panels; --score after the review
"""
from __future__ import annotations

import argparse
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
import fresh_run as R0  # noqa: E402
import split_test as P1  # noqa: E402
from crop_test import TRUTH  # noqa: E402
from pose_test import rowim, stack  # noqa: E402

OUT, STEPS = Path("runs/combo_test"), P1.STEPS
# arm -> (steps in which the old arm is hidden, steps in which the LoRA works)
ARMS = {"C": P1.ARMS["C"], "LE5": P1.ARMS["LE5"], "L10": P1.ARMS["L10"], "B": (P1.ARMS["LE5"][0], P1.ARMS["L10"][1])}
CHECK = "M075"                                                         # in both parts of the step split: stored C, LE5 and L10
LAB = ("old_remains", "look_wrong", "shoulder_off", "detail_lost", "render_look", "object_ok", "map_colour", "pose_ok", "degraded", "clean")
RENDERED = (*TRUTH, "e3_013", "e3_022", "e3_006")                      # render targets: render_look = yes; TRUTH: look_wrong = no
REAL = json.loads((OUT / "truth" / "sources.json").read_text())        # real photos of held things: render_look = no
SEED_PANELS = 20261229
MORE = {"look_wrong": 5, "map_colour": 3}                              # harm: B more often than C by more than this
LESS = {"pose_ok": 4, "object_ok": 3}                                  # harm: B less often than C by more than this
sha = R0.sha


def load():
    """[(case, spec, window)] of the 60 moves, last night's freeze, and the ids not used in the step split."""
    cases, specs = R0.load()
    z = json.loads(R0.FREEZE.read_text())
    v = [(c, specs[c["id"]], tuple(z["cases"][c["id"]]["window"])) for c in cases if c["group"] == "move"]
    used = {x[0]["id"] for part in P1.load()[0].values() for x in part}
    return v, z, [x[0]["id"] for x in v if x[0]["id"] not in used]


def digest():
    from multiprocessing import Pool  # noqa: PLC0415
    with Pool(4) as p:
        return dict(p.map(P1.S.one, load()[0], chunksize=1))


def plan_dict():
    v, _, new = load()
    return {"photos": [x[0]["id"] for x in v], "not_in_step_split": new, "steps": {"B": [list(q) for q in ARMS["B"]]}}


def freeze(a):
    f = OUT / "freeze.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the inputs are frozen")
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the drawing rule changed")
    (_, z, new), d = load(), digest()
    if [i for i in d if d[i]["prompt"] != z["cases"][i]["prompt"] or z["settings"]["steps"] != STEPS]:
        raise SystemExit("other prompts or steps than in the fresh run")
    f.write_text(json.dumps({"rule_sha": D.RULE_SHA, "settings": z["settings"], "repo": z["repo"], **plan_dict(), "jobs": d}, indent=1))
    print(f"frozen: {len(d)} images, {len(new)} photos not in the step split -> {f} ({sha(f.read_bytes())})")


def frozen():
    f = OUT / "freeze.json"
    if not f.exists():
        raise SystemExit("not frozen yet: --freeze first")
    z = json.loads(f.read_text())
    diff = [k for k, v in R0.used().items() if z["settings"].get(k) != v]
    if diff or D.rule_sha() != z["rule_sha"] or any(z[k] != v for k, v in plan_dict().items()):
        raise SystemExit(f"other settings, photos, steps or drawing rule than the frozen ones: {diff}")
    now = digest()
    bad = [k for k in set(now) | set(z["jobs"]) if now.get(k) != z["jobs"].get(k)]
    if bad:
        raise SystemExit(f"changed since the freeze: {sorted(bad)[:6]} ({len(bad)})")
    return z, sha(f.read_bytes())


def logged(fz):
    f = OUT / "generate.jsonl"
    rec = {e["id"]: e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = [str(p) for x in load()[0] if (p := OUT / "B" / f"{(i := x[0]['id'])}.png").exists()
           and (i not in rec or rec[i]["freeze"] != fz or rec[i]["png"] != sha(p.read_bytes()))]
    if bad:
        raise SystemExit(f"saved images without a matching log entry: {bad[:4]} ({len(bad)}). Look at them, move them away, rerun")


def stored(i, arm):
    return (OUT if arm == "B" else R0.OUT if arm == "C" else P1.OUT) / arm / f"{i}.png"


def generate(a):
    from PIL import Image  # noqa: PLC0415

    import e1k_isolate  # noqa: PLC0415
    from e3_editor import lora_sha  # noqa: PLC0415
    z, fz = frozen()
    s = z["settings"]
    if not a.lora or lora_sha(a.lora) != s["lora_sha"]:
        raise SystemExit(f"--generate needs --lora <the E1b map LoRA, sha {s['lora_sha']}>")
    repo = a.repo or z["repo"]
    if Path(repo).name != Path(z["repo"]).name:
        raise SystemExit(f"other base model: {Path(repo).name}, frozen {Path(z['repo']).name}")
    logged(fz)
    pipe = E.load_pipe(repo, a.offload)
    pipe.load_lora_weights(a.lora)
    tr = pipe.transformer
    blocks = len(tr.transformer_blocks) + len(tr.single_transformer_blocks)
    t, lo = P1.S.Timed(e1k_isolate.install(tr), blocks), P1.LoraSteps(tr)

    def run(m, win, prompt, arm):
        hide, on = ARMS[arm]
        t.set(R0.hidden(m, win, "Xo")[0], hide)
        lo.set(on)
        img = E.inpaint(pipe, m["src"], m["R"], win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=m["grey"])
        got = (t.st.calls, t.hidden_calls, lo.calls, lo.on_calls)
        want = (2 * STEPS * blocks, 2 * blocks * len(hide), 2 * STEPS, 2 * len(on))
        if got != want:
            raise SystemExit(f"{arm}: attention calls, hidden, transformer calls, with LoRA = {got}, expected {want}")
        return img.astype(int)

    # C and each setting alone must still give the stored images
    v = load()[0]
    c, spec, win = next(x for x in v if x[0]["id"] == CHECK)
    m = F.build(c, spec)
    for arm in ("C", "LE5", "L10"):
        ref = np.asarray(Image.open(stored(CHECK, arm)).convert("RGB")).astype(int)
        d = float(np.abs(run(m, win, z["jobs"][CHECK]["prompt"], arm) - ref).mean(-1)[m["R"]].mean())
        print(f"check: stored {CHECK} {arm}: mean difference inside R = {d:.2f} (limit {R0.CHECK_LIMIT})", flush=True)
        if d > R0.CHECK_LIMIT:
            raise SystemExit(f"check failed: stored {CHECK} {arm}")
        with (OUT / "checks.jsonl").open("a") as f:
            f.write(json.dumps({"id": CHECK, "arm": arm, "diff": round(d, 3), "freeze": fz}) + "\n")
    me, log = sha(Path(__file__).read_bytes()), (OUT / "generate.jsonl").open("a")
    for n, (c, spec, win) in enumerate(v, 1):
        i, path = c["id"], stored(c["id"], "B")
        if path.exists():
            continue
        buf = io.BytesIO()
        Image.fromarray(run(F.build(c, spec), win, z["jobs"][i]["prompt"], "B").astype(np.uint8)).save(buf, "PNG")
        path.parent.mkdir(parents=True, exist_ok=True)
        log.write(json.dumps({"id": i, "arm": "B", "hidden_steps": len(ARMS["B"][0]), "lora_steps": len(ARMS["B"][1]), "window": win,
                              "settings": s, "script_sha": me, "repo": repo, "freeze": fz, "png": sha(buf.getvalue())}) + "\n")
        log.flush()
        path.write_bytes(buf.getvalue())                             # after the log line, so no image exists without one
        print(f"  {n}/{len(v)} {i} B: done", flush=True)


def panels(a):
    from multiprocessing import Pool  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415
    _, fz = frozen()
    logged(fz)
    d, v = OUT / "blind", load()[0]
    if (d / "ledger.json").exists():
        raise SystemExit("a sitting exists; not overwriting it")
    miss = [f"{x[0]['id']} {arm}" for x in v for arm in ("C", "B") if not stored(x[0]["id"], arm).exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    img = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    with Pool(4) as p:
        box = dict(p.map(P1.layer, v))
    d.mkdir(parents=True, exist_ok=True)
    by, led, key = {x[0]["id"]: x for x in v}, [], []
    T = [(i, arm) for i in by for arm in ("C", "B")] + [(i, "truth") for i in (*RENDERED, *REAL)]
    random.Random(SEED_PANELS).shuffle(T)
    for n, (i, arm) in enumerate(T):
        pid, task = f"combo_{n:03d}", "person holding an object"
        if i in REAL:
            src = o = img(OUT / "truth" / f"{i}.jpg")
            x0, y0, x1, y1 = REAL[i]["box"]
            zoom, w = (max(0, x0 - 20), max(0, y0 - 20), x1 + 20, y1 + 20), (0, 0, src.shape[1], src.shape[0])
        elif arm == "truth":
            s = Path("runs/e3/scenes") / i
            src, o = img(s / "source.png"), img(s / "target.png")
            put = np.abs(img(s / "map.png").astype(int) - src.astype(int)).max(-1) > 30     # map paint, not a red shirt in the scene
            hit = P1.render_mask(i, "red") & put
            w, zoom = E.crop_window([hit | P1.render_mask(i, "blue") & put], hit.shape), P1.obj_box(hit)
        else:
            c, spec, w = by[i]
            src, o, zoom = img(c["image"]), img(stored(i, arm)), box[i]
            task = f"{c['target']} -> {FP.OBJ[spec['obj']['kind']]}"
            if o.shape != src.shape:
                raise SystemExit(f"{i} {arm}: wrong size")
        x0, y0, x1, y1 = (int(q) for q in w)
        crop = [q[y0:y1, x0:x1] for q in (src, o)] + [o[int(zoom[1]):int(zoom[3]), int(zoom[0]):int(zoom[2])]]
        stack([rowim([src, o], f"{pid}   {task}      source, output", 480), rowim(crop, "crop, object", 640)], d / f"{pid}.jpg")
        led.append({"panel": pid, "task": task, **{k: None for k in LAB}, "notes": ""})
        key.append({"panel": pid, "id": i, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(led)} panels -> {d}. Every label true / false")


def right(e):
    return e["object_ok"] and not (e["old_remains"] or e["look_wrong"] or e["shoulder_off"] or e["render_look"] or e["map_colour"])


def read(r, new):
    """r: {(id, arm): labels}; the registered reading of B against C. new: ids that were not in the step split."""
    ids = sorted({i for i, _ in r})
    n = lambda k, a, I=ids: sum(right(r[i, a]) if k == "right" else bool(r[i, a][k]) for i in I)  # noqa: E731

    def pair(I):
        b = sum(right(r[i, "B"]) and not right(r[i, "C"]) for i in I)
        c = sum(right(r[i, "C"]) and not right(r[i, "B"]) for i in I)
        return {"photos": len(I), "right": [n("right", "C", I), n("right", "B", I)], "b": b, "c": c, "p": round(E.sign_p(b, c), 5)}
    al, nw = pair(ids), pair([i for i in ids if i in set(new)])
    harm = [k for k, v in MORE.items() if n(k, "B") - n(k, "C") > v] + [k for k, v in LESS.items() if n(k, "C") - n(k, "B") > v]
    gain = al["p"] <= 0.05 and al["b"] - al["c"] >= 10 and nw["b"] >= nw["c"]
    keep = {k: 2 * n(k, "B") <= n(k, "C") for k in ("old_remains", "render_look")}
    lost = [k for k, v in keep.items() if not v]
    alone = "the LoRA switch alone goes on, without the hiding"
    text = (f"NO PASS: not used together; {alone}" if not gain else
            f"PARTLY, not a pass: the plastic look is not halved; not used together; {alone}, for bottles and balls only"
            if "render_look" in lost else
            f"PARTLY, not a pass: old arms not halved; {alone}" if lost else
            f"GAIN WITH HARM ({', '.join(harm)}), not a pass; {alone}" if harm else "PASS: both settings together")
    return {"counts_C_B": {k: [n(k, "C"), n(k, "B")] for k in ("right", *LAB)}, "all": al, "not_in_step_split": nw, "harm": harm,
            "halved": keep, "reading": text}


def score(a):
    d = OUT / "blind"
    led, key = json.loads((d / "ledger.json").read_text()), json.loads((d / "key.json").read_text())
    if [e["panel"] for e in led] != [k["panel"] for k in key]:
        raise SystemExit("ledger and key do not hold the same panels")
    bad = [e["panel"] for e in led if any(not isinstance(e[k], bool) for k in LAB)]
    if bad:
        raise SystemExit(f"labels missing in {len(bad)} panels: {bad[:5]}")
    r = {(k["id"], k["arm"]): e for e, k in zip(led, key)}
    out = read({k: v for k, v in r.items() if k[1] != "truth"}, load()[2])
    look = [not r[i, "truth"]["look_wrong"] for i in TRUTH]
    obj = [r[i, "truth"]["render_look"] for i in RENDERED] + [not r[i, "truth"]["render_look"] for i in REAL]
    out["known_look"], out["known_object"] = f"{sum(look)}/{len(look)}", f"{sum(obj)}/{len(obj)}"
    if sum(look) < len(look) - 1 or sum(obj) < len(obj) - 2:
        out["reading"] = "LABEL NOT RELIABLE: known examples were called wrong. " + out["reading"]
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def self_test():
    v, z, new = load()
    ids = [x[0]["id"] for x in v]
    assert len(ids) == 60 and len(new) == 26 and CHECK in ids and z["settings"]["steps"] == STEPS
    assert (list(ARMS["B"][0]), list(ARMS["B"][1])) == (list(range(5)), list(range(10))) and ARMS["C"] == (range(0), range(STEPS))
    assert all(stored(CHECK, a).exists() for a in ("C", "LE5", "L10")) and all(stored(i, "C").exists() for i in ids)
    assert all((OUT / "truth" / f"{i}.jpg").exists() for i in REAL) and len(set(RENDERED)) == 9 and len(REAL) == 8
    ok = {k: k in ("object_ok", "pose_ok") for k in LAB}
    bad = ok | {"old_remains": True, "render_look": True}

    def make(fix, B=ok, brk=()):
        r = {(i, a): dict(bad) for i in ids for a in ("C", "B")}
        for i in fix:
            r[i, "B"] = dict(B)
        for i in brk:
            r[i, "C"], r[i, "B"] = dict(ok), dict(bad)
        return r
    old = [i for i in ids if i not in new]
    assert read(make(()), new)["reading"].startswith("NO PASS") and read(make(old[:9]), new)["reading"].startswith("NO PASS")
    assert read(make(old + new[:4]), new)["reading"] == "PASS: both settings together"
    assert read(make(old[:12]), new)["reading"].startswith("PARTLY, not a pass: the plastic look")
    assert read(make(old, brk=new[:1]), new)["reading"].startswith("NO PASS")          # worse on the photos not used before
    r = make(old + new[:4])
    for i in ids:
        r[i, "B"]["old_remains"], r[i, "C"]["old_remains"] = i in ids[:12], i in ids[:20]
        r[i, "B"]["render_look"] = False
    assert read(r, new)["reading"].startswith("PARTLY, not a pass: old arms not halved"), read(r, new)
    r = make(old + new[:4])
    for i in new[10:15]:
        r[i, "B"]["pose_ok"] = False
    assert read(r, new)["harm"] == ["pose_ok"] and read(r, new)["reading"].startswith("GAIN WITH HARM")
    assert not right(ok | {"map_colour": True}) and not right(ok | {"object_ok": False}) and not right(ok | {"shoulder_off": True}) and right(ok | {"pose_ok": False})
    P1.self_test()                                                   # the switching code, step by step on a small transformer
    print("combo_test self-test OK")


def main():
    ap = argparse.ArgumentParser()
    for f in ("self-test", "freeze", "generate", "panels", "score", "offload"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--lora")
    ap.add_argument("--repo")
    a = ap.parse_args()
    for f in ("self_test", "freeze", "generate", "panels", "score"):
        if getattr(a, f):
            return self_test() if f == "self_test" else globals()[f](a)
    ap.print_help()


if __name__ == "__main__":
    main()
