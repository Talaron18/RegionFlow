"""Hand map test (MODERN_BASE_EVAL "Hand map test"): three maps of the same edit, combined step setting, no training.
     blob  today's draft: a rounded hand on top of the object
     G2    object in front of the hand, a simple thumb line on top
     G3    the posed 3D hand (bench/hand_map.py), approved by the user
Same for all three: photo, prompt, seed, repaint area R, window, old arm hidden in steps 1-5, LoRA in steps 1-10. The maps are read
from the frozen files in runs/hand_test/layers; the 3D code does not run on the GPU machine.

    python bench/hand_test.py --self-test
    python bench/hand_test.py --freeze                               # CPU, once
    python bench/hand_test.py --generate --lora /data/lora/e1b       # GPU: 1 check + 48 images; safe to run again
    python bench/hand_test.py --panels                               # blind panels; --score after the review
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
import combo_test as B1  # noqa: E402
import drafts as D  # noqa: E402
import e1_inpaint as E  # noqa: E402
import fresh_drafts as F  # noqa: E402
import fresh_prompts as FP  # noqa: E402
import fresh_run as R0  # noqa: E402
import split_test as P1  # noqa: E402
from pose_test import TRUTH as HELD  # noqa: E402
from pose_test import rowim, stack  # noqa: E402

OUT, MAPS = Path("runs/hand_test"), Path("runs/hand_map/maps")
LAYERS = OUT / "layers"
ARMS = {"blob": "C", "G2": "G2", "G3": "G3"}                              # arm -> name of its approved map file
IDS = ("M011", "M015", "M016", "M017", "M020", "M026", "M029", "M045", "M051", "M060", "M065", "M068", "M070", "M073", "M078", "M080")
STEPS, HIDE, LORA = P1.STEPS, *B1.ARMS["B"]
PARTS = ("fist", "wrong_hand", "twisted_wrist", "digits_wrong")
LAB = ("holds", *PARTS, "object_ok", "render_look", "old_remains", "look_wrong", "shoulder_off", "map_colour", "degraded", "clean")
# known examples: rendered contact grips hold; faults the user flagged in the combined test (B): {id: (label, value)}
FLAGGED = {"M051": ("holds", False), "M070": ("holds", False), "M018": ("digits_wrong", True), "M028": ("wrong_hand", True),
           "M074": ("twisted_wrist", True), "M075": ("twisted_wrist", True)}
MORE, LESS, SEED_PANELS = {"old_remains": 2, "look_wrong": 2, "render_look": 2, "map_colour": 2}, {"object_ok": 2}, 20261230
sha = R0.sha


def cases():
    v, z, _ = B1.load()
    return {x[0]["id"]: x for x in v}, z


def compose(src, lab):
    """The map picture: source outside R, grey inside, object red, arm blue."""
    out = src.copy()
    for k, col in ((1, E.MAP_GREY), (2, E.MAP_OBJ), (3, E.MAP_ARM)):
        out[(lab & 3) == k] = col
    return out


def read_layers(i):
    """{arm: labels 0 outside, 1 grey, 2 object, 3 arm; +4 old arm, +8 protected}, from the frozen files."""
    from PIL import Image  # noqa: PLC0415
    return {a: np.asarray(Image.open(LAYERS / f"{i}_{a}.png")) for a in ARMS}


def build(i, case):
    from PIL import Image  # noqa: PLC0415
    src, L = np.asarray(Image.open(case["image"]).convert("RGB")), read_layers(i)
    R = (L["G3"] & 3) > 0
    if any((((q & 3) > 0) != R).any() or q.shape != src.shape[:2] for q in L.values()):
        raise SystemExit(f"{i}: the three maps do not share one repaint area")
    m = {"src": src, "R": R, "old": (L["G3"] & 4) > 0, "keep": (L["G3"] & 8) > 0}
    return m, {a: compose(src, q) for a, q in L.items()}


def write_layers():
    """The approved maps as label files. The 3D maps are rebuilt here once and must equal the approved pictures."""
    from PIL import Image  # noqa: PLC0415

    import hand_map as H  # noqa: PLC0415
    LAYERS.mkdir(parents=True, exist_ok=True)
    for i, q in H.build().items():
        c0 = F.build(*cases()[0][i][:2])
        for a, name in ARMS.items():
            pic = np.asarray(Image.open(MAPS / f"{i}_{name}.png").convert("RGB"))
            if (pic != q["maps"][name]).any():
                raise SystemExit(f"{i} {name}: the rebuilt map differs from the approved one")
            is_ = lambda col, pic=pic, R=q["R"]: (pic == np.array(col, np.uint8)).all(-1) & R  # noqa: E731
            lab = q["R"].astype(np.uint8) + is_(E.MAP_OBJ) + 2 * is_(E.MAP_ARM) + 4 * c0["old"] + 8 * (c0["keep"] & ~q["R"])
            if (compose(q["src"], lab.astype(np.uint8)) != pic).any():
                raise SystemExit(f"{i} {name}: labels do not give the approved map")
            Image.fromarray(lab.astype(np.uint8)).save(LAYERS / f"{i}_{a}.png")


def digest():
    out = {}
    for i in IDS:
        c, spec, _ = cases_()[i]
        m = build(i, c)[0]
        w = R0.window(m)
        cells = R0.hidden(m, w, "Xo")[0]
        out[i] = {"source": sha(Path(c["image"]).read_bytes()), "layers": {a: sha(q.tobytes()) for a, q in read_layers(i).items()},
                  "window": list(w), "hidden": hashlib.sha256(np.packbits(cells).tobytes()).hexdigest()[:16],
                  "prompt": FP.prompt(i, spec["obj"]["kind"], "e1")}
    return out


def cases_(memo={}):  # noqa: B006
    if not memo:
        memo.update(cases()[0])
    return memo


def plan_dict():
    return {"photos": list(IDS), "arms": list(ARMS), "hidden_steps": list(HIDE), "lora_steps": list(LORA)}


def freeze(a):
    f = OUT / "freeze.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the inputs are frozen")
    z = cases()[1]
    write_layers()
    d = digest()
    if [i for i in d if d[i]["prompt"] != z["cases"][i]["prompt"]] or z["settings"]["steps"] != STEPS:
        raise SystemExit("other prompts or steps than in the fresh run")
    f.write_text(json.dumps({"settings": z["settings"], "repo": z["repo"], **plan_dict(), "jobs": d}, indent=1))
    print(f"frozen: {len(IDS) * len(ARMS)} images on {len(IDS)} photos -> {f} ({sha(f.read_bytes())})")


def frozen():
    f = OUT / "freeze.json"
    if not f.exists():
        raise SystemExit("not frozen yet: --freeze first")
    z = json.loads(f.read_text())
    diff = [k for k, v in R0.used().items() if z["settings"].get(k) != v]
    if diff or any(z[k] != v for k, v in plan_dict().items()):
        raise SystemExit(f"other settings, photos or steps than the frozen ones: {diff}")
    now = digest()
    bad = [f"{i} {k}" for i in z["jobs"] for k in z["jobs"][i] if now[i][k] != z["jobs"][i][k]]
    if bad:
        raise SystemExit(f"changed since the freeze: {bad[:6]} ({len(bad)})")
    return z, sha(f.read_bytes())


def logged(fz):
    f = OUT / "generate.jsonl"
    rec = {(e["id"], e["arm"]): e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = [str(p) for i in IDS for a in ARMS if (p := OUT / a / f"{i}.png").exists()
           and ((i, a) not in rec or rec[i, a]["freeze"] != fz or rec[i, a]["png"] != sha(p.read_bytes()))]
    if bad:
        raise SystemExit(f"saved images without a matching log entry: {bad[:4]} ({len(bad)}). Look at them, move them away, rerun")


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

    def run(m, win, prompt, ref):
        t.set(R0.hidden(m, win, "Xo")[0], HIDE)
        lo.set(LORA)
        img = E.inpaint(pipe, m["src"], m["R"], win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=ref)
        got = (t.st.calls, t.hidden_calls, lo.calls, lo.on_calls)
        want = (2 * STEPS * blocks, 2 * blocks * len(HIDE), 2 * STEPS, 2 * len(LORA))
        if got != want:
            raise SystemExit(f"attention calls, hidden, transformer calls, with LoRA = {got}, expected {want}")
        return img.astype(int)

    # the combined setting must still give its stored image
    c, spec, win = cases_()[B1.CHECK]
    m = F.build(c, spec)
    ref = np.asarray(Image.open(B1.stored(B1.CHECK, "B")).convert("RGB")).astype(int)
    d = float(np.abs(run(m, win, FP.prompt(B1.CHECK, spec["obj"]["kind"], "e1"), m["grey"]) - ref).mean(-1)[m["R"]].mean())
    print(f"check: stored {B1.CHECK} combined setting: mean difference inside R = {d:.2f} (limit {R0.CHECK_LIMIT})", flush=True)
    with (OUT / "checks.jsonl").open("a") as f:
        f.write(json.dumps({"id": B1.CHECK, "diff": round(d, 3), "freeze": fz}) + "\n")
    if d > R0.CHECK_LIMIT:
        raise SystemExit("check failed: the combined setting does not reproduce its stored image")
    me, log, n = sha(Path(__file__).read_bytes()), (OUT / "generate.jsonl").open("a"), 0
    for i in IDS:
        m, maps = build(i, cases_()[i][0])
        win = tuple(z["jobs"][i]["window"])
        for arm in ARMS:
            n, path = n + 1, OUT / arm / f"{i}.png"
            if path.exists():
                continue
            buf = io.BytesIO()
            Image.fromarray(run(m, win, z["jobs"][i]["prompt"], maps[arm]).astype(np.uint8)).save(buf, "PNG")
            path.parent.mkdir(parents=True, exist_ok=True)
            log.write(json.dumps({"id": i, "arm": arm, "window": win, "settings": s, "script_sha": me, "repo": repo, "freeze": fz,
                                  "png": sha(buf.getvalue())}) + "\n")
            log.flush()
            path.write_bytes(buf.getvalue())                         # after the log line, so no image exists without one
            print(f"  {n}/{len(IDS) * len(ARMS)} {i} {arm}: done", flush=True)


def hand_box(spec):
    """The same square for all versions: from the wrist over the hand."""
    a = spec["arm"]
    W, H, u = np.array(a["pts"][2], float), np.array(a["hand"], float), a["unit"]
    c = W + (H - W) / max(1e-6, np.linalg.norm(H - W)) * 0.32 * u
    return tuple(int(v) for v in (*(c - 0.68 * u), *(c + 0.68 * u)))


def cut(img, b):
    x0, y0 = max(0, int(b[0])), max(0, int(b[1]))
    return img[y0:max(y0 + 1, int(b[3])), x0:max(x0 + 1, int(b[2]))]


def panels(a):
    from PIL import Image  # noqa: PLC0415
    _, fz = frozen()
    logged(fz)
    d = OUT / "blind"
    if (d / "ledger.json").exists():
        raise SystemExit("a sitting exists; not overwriting it")
    miss = [f"{i} {a}" for i in IDS for a in ARMS if not (OUT / a / f"{i}.png").exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    img = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    J, side = json.loads(Path("bench/pose_joints.json").read_text()), {"l": "LEFT", "r": "RIGHT"}
    d.mkdir(parents=True, exist_ok=True)
    T = [(i, a) for i in IDS for a in ARMS] + [(i, "render") for i in HELD] + [(i, "flagged") for i in FLAGGED]
    random.Random(SEED_PANELS).shuffle(T)
    led, key = [], []
    for n, (i, arm) in enumerate(T):
        pid = f"hand_{n:03d}"
        if arm == "render":
            p = Path("runs/e3/scenes") / i
            src, o = img(p / "source.png"), img(p / "target.png")
            put = np.abs(img(p / "map.png").astype(int) - src.astype(int)).max(-1) > 30
            hit = P1.render_mask(i, "red") & put
            win, obj = E.crop_window([hit | P1.render_mask(i, "blue") & put], hit.shape), P1.obj_box(hit)
            hand, task = obj, "person holding an object"
        else:
            c, spec, win = cases_()[i]
            if arm == "flagged":
                o, red = img(B1.stored(i, "B")), F.build(c, spec)["obj"]
            else:
                o, red = img(OUT / arm / f"{i}.png"), (read_layers(i)[arm] & 3) == 2
                win = R0.window(build(i, c)[0])
            src, hand, obj = img(c["image"]), hand_box(spec), P1.obj_box(red)
            task = f"{c['target']} -> {FP.OBJ[spec['obj']['kind']]} [{side[J[i]['side']]} hand]"
            if o.shape != src.shape:
                raise SystemExit(f"{i} {arm}: wrong size")
        stack([rowim([src, o], f"{pid}   {task}      source, output", 480),
               rowim([cut(src, win), cut(o, win), cut(o, hand), cut(o, obj)], "source, output, hand, object", 640)], d / f"{pid}.jpg")
        led.append({"panel": pid, "task": task, **{k: None for k in LAB}, "notes": ""})
        key.append({"panel": pid, "id": i, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(led)} panels -> {d}. Every label true / false")


def good(e):
    return e["holds"] and not (e["wrong_hand"] or e["twisted_wrist"] or e["digits_wrong"])


def read(r):
    """r: {(id, arm): labels}; the registered reading, in fixed order."""
    ids = sorted({i for i, _ in r})
    n = lambda k, a: sum(good(r[i, a]) if k == "good_hand" else bool(r[i, a][k]) for i in ids)  # noqa: E731

    def against(x, y):
        b, c = (sum(good(r[i, p]) and not good(r[i, q]) for i in ids) for p, q in ((x, y), (y, x)))
        harm = [k for k, v in MORE.items() if n(k, x) - n(k, y) > v] + [k for k, v in LESS.items() if n(k, y) - n(k, x) > v]
        gain = E.sign_p(b, c) <= 0.05 and b - c >= 5
        return {"b": b, "c": c, "p": round(E.sign_p(b, c), 5), "harm": harm, "gain": gain, "win": gain and not harm}
    q = {"G3_blob": against("G3", "blob"), "G3_G2": against("G3", "G2"), "G2_blob": against("G2", "blob")}
    text = ("PASS: the 3D hand goes on, to new photos and into graph and training maps" if q["G3_blob"]["win"] and q["G3_G2"]["win"] else
            "THE SIMPLE MAP IS ENOUGH: G2 goes on; no proof that the 3D hand adds anything" if q["G2_blob"]["win"] else
            "THE 3D HAND HELPS, but is not shown to be better than G2: G3 goes on to new photos" if q["G3_blob"]["win"] else
            "GAIN WITH HARM, not a pass" if q["G3_blob"]["gain"] or q["G2_blob"]["gain"] else
            "NO PASS: no more hand maps at inference; hands are left to the training data")
    return {"photos": len(ids), "counts": {k: {a: n(k, a) for a in ARMS} for k in ("good_hand", *LAB)}, "compare": q, "reading": text}


def score(a):
    d = OUT / "blind"
    led, key = json.loads((d / "ledger.json").read_text()), json.loads((d / "key.json").read_text())
    if [e["panel"] for e in led] != [k["panel"] for k in key]:
        raise SystemExit("ledger and key do not hold the same panels")
    bad = [e["panel"] for e in led if any(not isinstance(e[k], bool) for k in LAB)]
    if bad:
        raise SystemExit(f"labels missing in {len(bad)} panels: {bad[:5]}")
    r = {(k["id"], k["arm"]): e for e, k in zip(led, key)}
    out = read({k: v for k, v in r.items() if k[1] in ARMS})
    ok = [r[i, "render"]["holds"] for i in HELD], [r[i, "flagged"][k] == v for i, (k, v) in FLAGGED.items()]
    out["known_holds"], out["known_faults"] = (f"{sum(q)}/{len(q)}" for q in ok)
    if sum(ok[0]) < len(ok[0]) - 1 or sum(ok[1]) < len(ok[1]) - 1:
        out["reading"] = "LABEL NOT RELIABLE: known examples were called wrong. " + out["reading"]
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def self_test():
    assert set(IDS) <= set(cases_()) and len(IDS) == 16 and (list(HIDE), list(LORA)) == (list(range(5)), list(range(10)))
    assert all((MAPS / f"{i}_{q}.png").exists() for i in IDS for q in ARMS.values()) and B1.stored(B1.CHECK, "B").exists()
    assert all(B1.stored(i, "B").exists() for i in FLAGGED) and len(set(HELD)) == 8
    src, lab = np.full((1, 6, 3), 9, np.uint8), np.array([[0, 1, 2, 3, 6, 8]], np.uint8)
    q = compose(src, lab)[0]
    assert [tuple(v) for v in q] == [(9, 9, 9), tuple(E.MAP_GREY), tuple(E.MAP_OBJ), tuple(E.MAP_ARM), tuple(E.MAP_OBJ), (9, 9, 9)]
    ok = {k: k in ("holds", "object_ok") for k in LAB}
    bad = ok | {"holds": False, "fist": True}
    make = lambda **g: {(i, a): dict(ok if i in range(*g.get(a, (0, 0))) else bad) for i in range(16) for a in ARMS}  # noqa: E731
    assert read(make())["reading"].startswith("NO PASS") and read(make(G3=(0, 4)))["reading"].startswith("NO PASS")
    assert read(make(G3=(0, 12), G2=(0, 5)))["reading"].startswith("PASS")
    assert read(make(G3=(0, 12), G2=(0, 9)))["reading"].startswith("THE SIMPLE MAP")
    assert read(make(G3=(0, 7), G2=(0, 4)))["reading"].startswith("THE 3D HAND HELPS")
    r = make(G3=(0, 12), G2=(0, 2))
    for i in range(3):
        r[i, "G3"]["look_wrong"] = True
    assert read(r)["reading"].startswith("GAIN WITH HARM") and read(r)["compare"]["G3_blob"]["harm"] == ["look_wrong"]
    assert not any(good(ok | {k: True}) for k in ("wrong_hand", "twisted_wrist", "digits_wrong")) and good(ok)
    assert D.rule_sha() == D.RULE_SHA
    P1.self_test()                                                   # the switching code, step by step on a small transformer
    print("hand_test self-test OK")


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
