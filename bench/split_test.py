"""Step-split test (MODERN_BASE_EVAL "Step split"): the 28 denoising steps are treated differently early and late. E1b LoRA, no
training. Everything else equals the fresh run: draft, R, crop, prompt, seed, settings.
  part hide : the old arm in the source is hidden early only, then seen. Photos: the 20 moves where C kept the old arm.
     Xo always hidden (stored)     LE5 hidden in steps 1-5     LE10 hidden in steps 1-10
  part lora : the LoRA works early only, then the base model finishes. Nothing hidden. Photos: all moves with a bottle or ball.
     C  LoRA in all steps (stored) L10 LoRA in steps 1-10      L20 LoRA in steps 1-20

    python bench/split_test.py --self-test
    python bench/split_test.py --freeze                               # CPU, once
    python bench/split_test.py --generate --lora /data/lora/e1b       # GPU: 4 checks + 80 images; safe to run again
    python bench/split_test.py --panels                               # blind panels; --score after the review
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
import switch_test as S  # noqa: E402
from crop_test import TRUTH  # noqa: E402
from pose_test import rowim, stack  # noqa: E402

OUT = Path("runs/split_test")
STEPS, ALL = S.STEPS, range(S.STEPS)
# arm -> (steps in which the old arm is hidden, steps in which the LoRA works)
ARMS = {"LE5": (range(5), ALL), "LE10": (range(10), ALL), "L10": (range(0), range(10)), "L20": (range(0), range(20)),
        "C": (range(0), ALL), "Xo": (ALL, ALL), "base": (range(0), range(0))}
PARTS = {"hide": ("Xo", "LE5", "LE10"), "lora": ("C", "L10", "L20")}
NEW = ("LE5", "LE10", "L10", "L20")
LAB = {"hide": S.LAB, "lora": ("render_look", "object_ok", "map_colour", "old_remains", "look_wrong", "pose_ok", "degraded", "clean")}
RENDERED = ("e3_013", "e3_022", "e3_011", "e3_005")                    # render targets, two bottles and two balls: render_look = yes
REAL = json.loads((OUT / "truth" / "sources.json").read_text())        # real photos of held bottles: render_look = no
SEED_PANELS, OFF_LIMIT = 20261228, 0.5
sha = R0.sha


class LoraSteps:
    """Turns the LoRA on or off per denoising step. The pipeline calls the transformer twice per step (prompt, empty prompt); the
    state is set before every call, so nothing carries over from the image before."""

    def __init__(self, tr):
        self.tr, self.on, self.calls, self.on_calls = tr, ALL, 0, 0
        tr.register_forward_pre_hook(self.hook)

    def set(self, on):
        self.on, self.calls, self.on_calls = on, 0, 0

    def hook(self, *_):
        if self.calls // 2 in self.on:
            self.tr.enable_lora()
            self.on_calls += 1
        else:
            self.tr.disable_lora()
        self.calls += 1


def load():
    """{part: [(case, spec, window)]} and last night's freeze. The lora photos are chosen by the object, not by how C looked."""
    cases, specs = R0.load()
    z = json.loads(R0.FREEZE.read_text())
    t = {c["id"]: (c, specs[c["id"]], tuple(z["cases"][c["id"]]["window"])) for c in cases}
    kind = [i for i in t if t[i][0]["group"] == "move" and t[i][1]["obj"]["kind"] in ("bottle", "ball")]
    return {"hide": [t[i] for i in S.PHOTOS], "lora": [t[i] for i in sorted(kind)]}, z


def digest():
    from multiprocessing import Pool  # noqa: PLC0415
    P, _ = load()
    t = {x[0]["id"]: x for v in P.values() for x in v}
    with Pool(4) as p:
        return dict(p.map(S.one, [t[i] for i in sorted(t)], chunksize=1))


def plan_dict():
    P, _ = load()
    return {"photos": {k: [x[0]["id"] for x in v] for k, v in P.items()},
            "steps": {a: [list(ARMS[a][0]), list(ARMS[a][1])] for a in NEW}}


def freeze(a):
    f = OUT / "freeze.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the inputs are frozen")
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the drawing rule changed")
    (_, z), d = load(), digest()
    if [i for i in d if d[i]["prompt"] != z["cases"][i]["prompt"] or z["settings"]["steps"] != STEPS]:
        raise SystemExit("other prompts or steps than in the fresh run")
    f.write_text(json.dumps({"rule_sha": D.RULE_SHA, "settings": z["settings"], "repo": z["repo"], **plan_dict(), "jobs": d}, indent=1))
    print(f"frozen: {len(jobs())} images on {len(d)} photos -> {f} ({sha(f.read_bytes())})")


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


def jobs():
    P, _ = load()
    return [(x, arm) for part, v in P.items() for x in v for arm in PARTS[part][1:]]


def logged(fz):
    f = OUT / "generate.jsonl"
    rec = {(e["id"], e["arm"]): e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = [str(p) for x, arm in jobs() if (p := OUT / arm / f"{x[0]['id']}.png").exists()
           and ((k := (x[0]["id"], arm)) not in rec or rec[k]["freeze"] != fz or rec[k]["png"] != sha(p.read_bytes()))]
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
    tr = pipe.transformer
    blocks = len(tr.transformer_blocks) + len(tr.single_transformer_blocks)
    t, lo = S.Timed(e1k_isolate.install(tr), blocks), None

    def run(m, win, prompt, arm):
        hide, on = ARMS[arm]
        t.set(R0.hidden(m, win, "Xo")[0], hide)
        if lo:
            lo.set(on)
        img = E.inpaint(pipe, m["src"], m["R"], win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=m["grey"])
        got = (t.st.calls, t.hidden_calls) + ((lo.calls, lo.on_calls) if lo else ())
        want = (2 * STEPS * blocks, 2 * blocks * len(hide)) + ((2 * STEPS, 2 * len(on)) if lo else ())
        if got != want:
            raise SystemExit(f"{arm}: attention calls, hidden, transformer calls, with LoRA = {got}, expected {want}")
        return img.astype(int)

    def check(name, x, y, R, limit):
        d = float(np.abs(x - y).mean(-1)[R].mean())
        print(f"check: {name}: mean difference inside R = {d:.2f} (limit {limit})")
        if d > limit:
            raise SystemExit("check failed: " + name)

    # LoRA off must be the base model itself; both ends must still give the stored images
    P, _ = load()
    c, spec, win = P["lora"][0]
    m, p = F.build(c, spec), z["jobs"][c["id"]]["prompt"]
    plain = run(m, win, p, "base")                                  # before any LoRA is loaded
    pipe.load_lora_weights(a.lora)
    lo = LoraSteps(tr)
    check("LoRA switched off = the model before the LoRA was loaded", run(m, win, p, "base"), plain, m["R"], OFF_LIMIT)
    for arm in ("C", "Xo"):
        ref = np.asarray(Image.open(R0.OUT / arm / f"{c['id']}.png").convert("RGB")).astype(int)
        x = run(m, win, p, arm)
        check(f"stored {c['id']} {arm}", x, ref, m["R"], R0.CHECK_LIMIT)
        if arm == "C" and float(np.abs(x - plain).mean(-1)[m["R"]].mean()) < 1:
            raise SystemExit("the LoRA has no effect")
    me, log, last = sha(Path(__file__).read_bytes()), (OUT / "generate.jsonl").open("a"), (None, None)
    for (c, spec, win), arm in jobs():
        i, path = c["id"], OUT / arm / f"{c['id']}.png"
        if path.exists():
            continue
        if last[0] != i:
            last = (i, F.build(c, spec))
        buf = io.BytesIO()
        Image.fromarray(run(last[1], win, z["jobs"][i]["prompt"], arm).astype(np.uint8)).save(buf, "PNG")
        path.parent.mkdir(parents=True, exist_ok=True)
        log.write(json.dumps({"id": i, "arm": arm, "hidden_steps": len(ARMS[arm][0]), "lora_steps": len(ARMS[arm][1]), "window": win,
                              "settings": s, "script_sha": me, "repo": repo, "freeze": fz, "png": sha(buf.getvalue())}) + "\n")
        log.flush()
        path.write_bytes(buf.getvalue())                             # after the log line, so no image exists without one
        print(f"  {i} {arm}: done")


def obj_box(m):
    ys, xs = np.nonzero(m)
    e = 0.65 * max(np.ptp(xs), np.ptp(ys)) + 10
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    return max(0, int(cx - e)), max(0, int(cy - e)), min(m.shape[1], int(cx + e)), min(m.shape[0], int(cy + e))


def render_mask(i, colour):
    from PIL import Image  # noqa: PLC0415
    q = np.asarray(Image.open(Path("runs/e3/scenes") / i / "map.png").convert("RGB")).astype(int)
    r, g, b = q[..., 0], q[..., 1], q[..., 2]
    return (r > 170) & (g < 90) & (b < 90) if colour == "red" else (b > 170) & (r < 90) & (g < 120)


def layer(x):
    m = F.build(x[0], x[1])
    return x[0]["id"], obj_box(m["obj"])


def panels(a):
    from multiprocessing import Pool  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415
    _, fz = frozen()
    logged(fz)
    d, (P, _) = OUT / "blind", load()
    if (d / "ledger.json").exists():
        raise SystemExit("a sitting exists; not overwriting it")
    where = lambda i, arm: (OUT if arm in NEW else R0.OUT) / arm / f"{i}.png"  # noqa: E731
    miss = [f"{x[0]['id']} {arm}" for part, v in P.items() for x in v for arm in PARTS[part] if not where(x[0]["id"], arm).exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    img = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    with Pool(4) as p:
        box = dict(p.map(layer, P["lora"]))
    d.mkdir(parents=True, exist_ok=True)
    led, key, rng = {}, {}, random.Random(SEED_PANELS)
    for part, v in P.items():
        by = {x[0]["id"]: x for x in v}
        T = [(i, arm) for i in by for arm in PARTS[part]] + [(i, "truth") for i in (TRUTH if part == "hide" else (*RENDERED, *REAL))]
        rng.shuffle(T)
        led[part], key[part] = [], []
        for n, (i, arm) in enumerate(T):
            pid, zoom = f"{part}_{n:03d}", None
            if i in REAL:
                src = o = img(OUT / "truth" / f"{i}.jpg")
                x0, y0, x1, y1 = REAL[i]["box"]
                zoom, w = (max(0, x0 - 20), max(0, y0 - 20), x1 + 20, y1 + 20), (0, 0, src.shape[1], src.shape[0])
                task = "person holding an object"
            elif arm == "truth":
                s = Path("runs/e3/scenes") / i
                src, o, task = img(s / "source.png"), img(s / "target.png"), "person holding an object"
                hit = render_mask(i, "blue" if part == "hide" else "red")
                w, zoom = E.crop_window([hit], hit.shape), obj_box(hit)
            else:
                c, spec, w = by[i]
                src, o, zoom = img(c["image"]), img(where(i, arm)), box.get(i)
                task = f"{c['target']} -> {FP.OBJ[spec['obj']['kind']]}"
                if o.shape != src.shape:
                    raise SystemExit(f"{i} {arm}: wrong size")
            x0, y0, x1, y1 = (int(q) for q in w)
            crop = [q[y0:y1, x0:x1] for q in (src, o)]
            if part == "lora":
                crop.append(o[int(zoom[1]):int(zoom[3]), int(zoom[0]):int(zoom[2])])
            stack([rowim([src, o], f"{pid}   {task}      source, output", 480), rowim(crop, "crop", 640)], d / f"{pid}.jpg")
            led[part].append({"panel": pid, "task": task, **{k: None for k in LAB[part]}, "notes": ""})
            key[part].append({"panel": pid, "id": i, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(led['hide'])} hide and {len(led['lora'])} lora panels -> {d}. Every label true / false")


def read(part, r):
    """r: {(id, arm): labels}; the registered reading of a part. Each new arm against the stored one."""
    ref, *new = PARTS[part]
    ids = sorted({i for i, _ in r})
    ok = S.good if part == "hide" else (lambda e: not e["render_look"])
    n = lambda k, a: sum(ok(r[i, a]) if k == "good" else bool(r[i, a][k]) for i in ids)  # noqa: E731
    up = {"old_remains": 3, "degraded": 3} if part == "hide" else {"map_colour": 2, "old_remains": 3, "look_wrong": 3}
    down = {"pose_ok": 3} if part == "hide" else {"pose_ok": 3, "object_ok": 2}
    out = {"photos": len(ids), "counts": {k: {a: n(k, a) for a in PARTS[part]} for k in ("good", *LAB[part])}, "arms": {}}
    for a in new:
        b = sum(ok(r[i, a]) and not ok(r[i, ref]) for i in ids)
        c = sum(ok(r[i, ref]) and not ok(r[i, a]) for i in ids)
        harm = [k for k, v in up.items() if n(k, a) - n(k, ref) > v] + [k for k, v in down.items() if n(k, ref) - n(k, a) > v]
        gain = E.sign_p(b, c) <= 0.05 and b - c >= 5
        out["arms"][a] = {"b": b, "c": c, "p": round(E.sign_p(b, c), 5), "harm": harm, "gain": gain, "pass": gain and not harm}
    win = sorted([a for a in new if out["arms"][a]["pass"]], key=lambda a: (-n("good", a), new.index(a)))
    out["reading"] = ("UNDECIDED: fewer than 5 photos to repair" if len(ids) - n("good", ref) < 5 else
                      f"PASS: {win[0]}" if win else
                      "GAIN WITH HARM, not a pass" if any(v["gain"] for v in out["arms"].values()) else "NO PASS: no large gain")
    return out


def score(a):
    d = OUT / "blind"
    led, key, out = json.loads((d / "ledger.json").read_text()), json.loads((d / "key.json").read_text()), {}
    for part in PARTS:
        if [e["panel"] for e in led[part]] != [k["panel"] for k in key[part]]:
            raise SystemExit(f"{part}: ledger and key do not hold the same panels")
        bad = [e["panel"] for e in led[part] if any(not isinstance(e[k], bool) for k in LAB[part])]
        if bad:
            raise SystemExit(f"{part}: labels missing in {len(bad)} panels: {bad[:5]}")
        r = {(k["id"], k["arm"]): e for e, k in zip(led[part], key[part])}
        out[part] = read(part, {k: v for k, v in r.items() if k[1] != "truth"})
        t = [not r[i, "truth"]["look_wrong"] for i in TRUTH] if part == "hide" else \
            [r[i, "truth"]["render_look"] for i in RENDERED] + [not r[i, "truth"]["render_look"] for i in REAL]
        out[part]["truth_right"] = f"{sum(t)}/{len(t)}"
        if sum(t) < len(t) - 1:
            out[part]["reading"] = "LABEL NOT RELIABLE: known examples were called wrong. " + out[part]["reading"]
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def self_test():
    import torch  # noqa: PLC0415
    from peft import LoraConfig  # noqa: PLC0415

    import e1k_isolate  # noqa: PLC0415
    from e3q_attn import _inputs, _run, _tiny  # noqa: PLC0415
    P, z = load()
    assert [len(v) for v in P.values()] == [20, 20] and len(jobs()) == 80 and z["settings"]["steps"] == STEPS and len(REAL) == 4
    # the LoRA switch, together with the hiding switch, on a tiny transformer called as the pipeline does (twice per step)
    cells = np.zeros(12, bool)
    cells[[1, 2, 5, 6]] = True
    x, txt, ii, ti, n = _inputs(5)

    def model(lora):
        m = _tiny()
        if lora:
            torch.manual_seed(3)
            m.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"]))
            for k, q in m.named_parameters():
                if "lora_B" in k:
                    torch.nn.init.normal_(q, std=0.3)
        return m.eval()

    ref = {}
    for lora in (False, True):
        for hide in (False, True):
            m = model(lora)
            e1k_isolate.install(m).set_cells(cells if hide else np.zeros(12, bool))
            ref[lora, hide] = _run(m, x, txt, ii, ti)[0][:, :n]
    assert not torch.allclose(ref[False, False], ref[True, False], atol=1e-3)
    m = model(True)
    t, lo = S.Timed(e1k_isolate.install(m), 4), LoraSteps(m)
    for hide, on in ((range(0), range(2)), (range(2), range(5)), (range(0), range(0)), (range(3), range(1)), (range(5), range(5))):
        t.set(cells, hide)
        lo.set(on)
        for step in range(5):
            for _ in range(2):
                o = _run(m, x, txt, ii, ti)[0][:, :n]
                assert torch.allclose(o, ref[step in on, step in hide], atol=1e-5), (hide, on, step)
        assert (t.st.calls, t.hidden_calls, lo.calls, lo.on_calls) == (40, 8 * len(hide), 10, 2 * len(on))
    # the readings
    for part, good, bad in (("hide", {}, {"look_wrong": True}), ("lora", {}, {"render_look": True})):
        ref_arm, a1, a2 = PARTS[part]
        lab = {k: False for k in LAB[part]} | {k: True for k in ("pose_ok", "object_ok") if k in LAB[part]}
        r = {(i, a): lab | bad for i in range(20) for a in PARTS[part]}
        assert read(part, r)["reading"].startswith("NO PASS")
        for i in range(5):
            r[i, a2] = lab | good
        assert read(part, r)["reading"] == f"PASS: {a2}"
        for i in range(4):
            r[i, a2] = r[i, a2] | {"old_remains": True} | ({"render_look": False} if part == "lora" else {})
        assert not read(part, r)["arms"][a2]["pass"]
        for i in range(17):
            r[i, ref_arm] = dict(lab)
        assert read(part, r)["reading"].startswith("UNDECIDED")
    r = {(i, a): {k: False for k in LAB["lora"]} | {"pose_ok": True, "object_ok": True, "render_look": a == "C", "map_colour": a == "L10" and i < 3}
         for i in range(20) for a in PARTS["lora"]}
    q = read("lora", r)
    assert q["arms"]["L10"]["harm"] == ["map_colour"] and q["reading"] == "PASS: L20"
    print("split_test self-test OK")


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
