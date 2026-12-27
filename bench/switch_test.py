"""Early / late test (MODERN_BASE_EVAL "Hiding the old arm only early or only late"): the old arm in the source is hidden from
the model (as in Xo) during only a part of the 28 denoising steps. E1b LoRA, no training.
  C    never hidden (last night)            Xo   always hidden (last night)
  EL10 seen in steps 1-10, then hidden      EL20 seen in steps 1-20, then hidden       (the user's order)
  LE20 hidden in steps 1-20, then seen      LE24 hidden in steps 1-24, then seen       (the reverse)
Everything else equals last night's run: draft, R, crop, prompt, seed, settings. Photos: the 20 moves where C kept the old arm.

    python bench/switch_test.py --self-test
    python bench/switch_test.py --freeze                              # CPU, once
    python bench/switch_test.py --generate --lora /data/lora/e1b      # GPU: 2 checks + 80 images; safe to run again
    python bench/switch_test.py --panels                              # blind panels; --score after the review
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
import fresh_run as R0  # noqa: E402
from crop_test import TRUTH  # noqa: E402
from pose_test import rowim, stack  # noqa: E402

OUT = Path("runs/switch_test")
STEPS = 28
HIDE = {"C": range(0), "Xo": range(STEPS), "EL10": range(10, STEPS), "EL20": range(20, STEPS), "LE24": range(24), "LE20": range(20)}
NEW = ("EL10", "EL20", "LE20", "LE24")
PHOTOS = ("M001", "M003", "M011", "M012", "M021", "M025", "M040", "M041", "M045", "M049", "M054", "M055", "M058", "M063", "M065",
          "M070", "M075", "M080", "M082", "M085")                     # C kept the old arm in the reviewed ledger
LAB = ("old_remains", "look_wrong", "detail_lost", "degraded", "pose_ok", "clean")
SEED_PANELS, ALPHA, GAIN, HARM = 20261227, 0.05, 5, 3
sha = R0.sha


class Timed:
    """Turns the E1k isolation on in some denoising steps only. The pipeline makes two transformer calls per step (prompt, then
    empty prompt) and every block asks for its mask once, so the step follows from the number of masks asked for."""

    def __init__(self, state, blocks):
        self.st, self.per_step, self.base, self.hide, self.hidden_calls, self.open = state, 2 * blocks, state.mask, range(0), 0, None
        state.mask = self.mask

    def set(self, cells, hide):
        self.st.set_cells(cells)
        self.hide, self.hidden_calls, self.open = hide, 0, None

    def mask(self, L, device):
        import torch  # noqa: PLC0415
        step = self.st.calls // self.per_step
        m = self.base(L, device)                                       # counts the call and checks the layout
        if step in self.hide:
            self.hidden_calls += 1
            return m
        if self.open is None or self.open.shape != m.shape or self.open.device != m.device:
            self.open = torch.ones_like(m)
        return self.open


def load():
    cases, specs = R0.load()
    z = json.loads(R0.FREEZE.read_text())
    if z["settings"]["steps"] != STEPS:
        raise SystemExit("the frozen run used another number of steps")
    c = {c["id"]: c for c in cases}
    return [(c[i], specs[i], tuple(z["cases"][i]["window"])) for i in PHOTOS], z


def one(t):
    c, spec, w = t
    m = F.build(c, spec)
    cells = R0.hidden(m, w, "Xo")[0]
    h = hashlib.sha256(Path(c["image"]).read_bytes())
    for q in (m["grey"][m["R"]], np.packbits(m["R"]), np.packbits(cells)):       # inside R only: JPEG pixels differ by library
        h.update(q.tobytes())
    return c["id"], {"inputs": h.hexdigest()[:16], "window": list(w), "hidden": int(cells.sum()),
                     "prompt": FP.prompt(c["id"], spec["obj"]["kind"], "e1")}


def digest():
    from multiprocessing import Pool  # noqa: PLC0415
    with Pool(4) as p:
        return dict(p.map(one, load()[0], chunksize=1))


def freeze(a):
    f = OUT / "freeze.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the inputs are frozen")
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the drawing rule changed")
    (_, z), d = load(), digest()
    old = [i for i in d if d[i]["prompt"] != z["cases"][i]["prompt"]]
    if old:
        raise SystemExit(f"other prompts than last night: {old}")
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"rule_sha": D.RULE_SHA, "settings": z["settings"], "repo": z["repo"],
                             "hidden_steps": {k: list(HIDE[k]) for k in NEW}, "jobs": d}, indent=1))
    print(f"frozen: {len(d)} photos x {len(NEW)} arms -> {f} ({sha(f.read_bytes())})")


def frozen():
    f = OUT / "freeze.json"
    if not f.exists():
        raise SystemExit("not frozen yet: --freeze first")
    z = json.loads(f.read_text())
    diff = [k for k, v in R0.used().items() if z["settings"].get(k) != v]
    if diff or D.rule_sha() != z["rule_sha"] or z["hidden_steps"] != {k: list(HIDE[k]) for k in NEW}:
        raise SystemExit(f"other settings, steps or drawing rule than the frozen ones: {diff}")
    now = digest()
    bad = [k for k in set(now) | set(z["jobs"]) if now.get(k) != z["jobs"].get(k)]
    if bad:
        raise SystemExit(f"changed since the freeze: {sorted(bad)[:6]} ({len(bad)})")
    return z, sha(f.read_bytes())


def logged(z, fz):
    f = OUT / "generate.jsonl"
    rec = {(e["id"], e["arm"]): e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = [str(p) for i in z["jobs"] for arm in NEW if (p := OUT / arm / f"{i}.png").exists()
           and ((i, arm) not in rec or rec[i, arm]["freeze"] != fz or rec[i, arm]["png"] != sha(p.read_bytes()))]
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
    logged(z, fz)
    pipe = E.load_pipe(repo, a.offload)
    pipe.load_lora_weights(a.lora)
    blocks = len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks)
    t = Timed(e1k_isolate.install(pipe.transformer), blocks)

    def run(m, win, prompt, arm):
        t.set(R0.hidden(m, win, "Xo")[0], HIDE[arm])
        img = E.inpaint(pipe, m["src"], m["R"], win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=m["grey"])
        if t.st.calls != 2 * STEPS * blocks or t.hidden_calls != 2 * blocks * len(HIDE[arm]):
            raise SystemExit(f"{arm}: hidden in {t.hidden_calls} of {t.st.calls} attention calls, "
                             f"expected {2 * blocks * len(HIDE[arm])} of {2 * STEPS * blocks}")
        return img

    todo = load()[0]
    c, spec, win = todo[1]                                       # both ends must still give last night's images
    m = F.build(c, spec)
    for arm in ("C", "Xo"):
        ref = np.asarray(Image.open(R0.OUT / arm / f"{c['id']}.png").convert("RGB"))
        diff = float(np.abs(run(m, win, z["jobs"][c["id"]]["prompt"], arm).astype(int) - ref.astype(int)).mean(-1)[m["R"]].mean())
        print(f"check: mean difference from last night's {c['id']} {arm} inside R = {diff:.2f} (limit {R0.CHECK_LIMIT})")
        if diff > R0.CHECK_LIMIT:
            raise SystemExit("this machine no longer reproduces the logged output")
    me, log = sha(Path(__file__).read_bytes()), (OUT / "generate.jsonl").open("a")
    for c, spec, win in todo:
        left, m = [arm for arm in NEW if not (OUT / arm / f"{c['id']}.png").exists()], None
        for arm in left:
            m = m or F.build(c, spec)
            path, buf = OUT / arm / f"{c['id']}.png", io.BytesIO()
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(run(m, win, z["jobs"][c["id"]]["prompt"], arm)).save(buf, "PNG")
            log.write(json.dumps({"id": c["id"], "arm": arm, "hidden_steps": list(HIDE[arm]), "window": win, "settings": s,
                                  "script_sha": me, "repo": repo, "freeze": fz, "png": sha(buf.getvalue())}) + "\n")
            log.flush()
            path.write_bytes(buf.getvalue())                     # after the log line, so no image exists without one
            print(f"  {c['id']} {arm}: done")


def panels(a):
    from PIL import Image  # noqa: PLC0415
    z, fz = frozen()
    logged(z, fz)
    d = OUT / "blind"
    if (d / "ledger.json").exists():
        raise SystemExit("a sitting exists; not overwriting it")
    where = lambda i, arm: (OUT if arm in NEW else R0.OUT) / arm / f"{i}.png"  # noqa: E731
    miss = [f"{i} {arm}" for i in z["jobs"] for arm in HIDE if not where(i, arm).exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    img = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    todo = {c["id"]: (c, spec, w) for c, spec, w in load()[0]}
    T = [(i, arm) for i in todo for arm in HIDE] + [(t, "truth") for t in TRUTH]
    random.Random(SEED_PANELS).shuffle(T)
    d.mkdir(parents=True, exist_ok=True)
    led, key = [], []
    for n, (i, arm) in enumerate(T):
        pid = f"switch_{n:03d}"
        if arm == "truth":
            s = Path("runs/e3/scenes") / i
            src, o, q = img(s / "source.png"), img(s / "target.png"), img(s / "map.png").astype(int)
            hit = (q[..., 2] > 170) & (q[..., 0] < 90) & (q[..., 1] < 120)
            w, task = E.crop_window([hit], hit.shape), "person holding an object"
        else:
            c, spec, w = todo[i]
            src, o, task = img(c["image"]), img(where(i, arm)), f"{c['target']} -> {FP.OBJ[spec['obj']['kind']]}"
            if o.shape != src.shape:
                raise SystemExit(f"{i} {arm}: wrong size")
        x0, y0, x1, y1 = (int(v) for v in w)
        stack([rowim([src, o], f"{pid}   {task}      source, output", 480), rowim([q[y0:y1, x0:x1] for q in (src, o)], "crop", 640)], d / f"{pid}.jpg")
        led.append({"panel": pid, "task": task, **{k: None for k in LAB}, "notes": ""})
        key.append({"panel": pid, "id": i, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(T)} panels -> {d}. Every label true / false")


def good(e):
    """The aim: the old arm is gone AND the person still looks right."""
    return not e["old_remains"] and not e["look_wrong"]


def read(r):
    """r: {(id, arm): labels} for all six arms; the registered reading. Each new arm against Xo on `good`."""
    ids = sorted({i for i, _ in r})
    n = lambda k, a: sum(good(r[i, a]) if k == "good" else bool(r[i, a][k]) for i in ids)  # noqa: E731
    out = {"photos": len(ids), "counts": {k: {a: n(k, a) for a in HIDE} for k in ("good",) + LAB}, "arms": {}}
    for a in NEW:
        b = sum(good(r[i, a]) and not good(r[i, "Xo"]) for i in ids)
        c = sum(good(r[i, "Xo"]) and not good(r[i, a]) for i in ids)
        p = E.sign_p(b, c)
        harm = [k for k in ("old_remains", "degraded") if n(k, a) - n(k, "Xo") > HARM]
        harm += ["pose_ok"] if n("pose_ok", "Xo") - n("pose_ok", a) > HARM else []
        out["arms"][a] = {"b": b, "c": c, "p": round(p, 5), "harm": harm, "pass": p <= ALPHA and b - c >= GAIN and not harm}
    ok = [a for a in NEW if out["arms"][a]["pass"]]
    ok.sort(key=lambda a: (-n("good", a), n("old_remains", a), n("degraded", a), NEW.index(a)))
    room = len(ids) - n("good", "Xo")
    out["reading"] = (f"UNDECIDED: Xo already good in all but {room}" if room < GAIN else
                      f"PASS: {ok[0]} goes on to the other 40 photos" if ok else
                      "NO PASS: no large gain; hiding by time stops, no other switch points")
    return out


def score(a):
    d = OUT / "blind"
    led, key = json.loads((d / "ledger.json").read_text()), json.loads((d / "key.json").read_text())
    if [e["panel"] for e in led] != [k["panel"] for k in key]:
        raise SystemExit("ledger and key do not hold the same panels")
    bad = [e["panel"] for e in led if any(not isinstance(e[k], bool) for k in LAB)]
    if bad:
        raise SystemExit(f"labels missing in {len(bad)} panels: {bad[:5]}")
    r = {(k["id"], k["arm"]): e for e, k in zip(led, key)}
    out = read({k: v for k, v in r.items() if k[1] != "truth"})
    right = sum(not r[t, "truth"]["look_wrong"] for t in TRUTH)
    out["truth_look_right"] = f"{right}/{len(TRUTH)}"
    if right < len(TRUTH) - 1:
        out["reading"] = "LABEL NOT RELIABLE: true re-posed people were called wrong. " + out["reading"]
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def self_test():
    import torch  # noqa: PLC0415

    import e1k_isolate  # noqa: PLC0415
    from e3q_attn import _inputs, _run, _tiny  # noqa: PLC0415
    # the switch, on a tiny transformer called as the pipeline does: two calls per step
    cells = np.zeros(12, bool)
    cells[[1, 2, 5, 6]] = True
    x, txt, ii, ti, n = _inputs(5)
    ref = {}
    for name, c in (("open", np.zeros(12, bool)), ("hidden", cells)):
        m = _tiny()
        e1k_isolate.install(m).set_cells(c)
        ref[name] = _run(m, x, txt, ii, ti)[0][:, :n]
    assert not torch.allclose(ref["open"], ref["hidden"], atol=1e-4)
    m = _tiny()
    t = Timed(e1k_isolate.install(m), 4)                         # 2 double + 2 single blocks
    for hide in (range(2), range(2, 5), range(0), range(5)):
        t.set(cells, hide)
        for step in range(5):
            for _ in range(2):
                o = _run(m, x, txt, ii, ti)[0][:, :n]
                assert torch.allclose(o, ref["hidden" if step in hide else "open"], atol=1e-6), (hide, step)
        assert t.st.calls == 40 and t.hidden_calls == 8 * len(hide)
    assert sorted([*HIDE["EL20"], *HIDE["LE20"]]) == list(range(STEPS)) and [len(HIDE[k]) for k in NEW] == [18, 8, 20, 24]
    # the photos are those where C kept the arm in the reviewed ledger
    d = R0.OUT / "blind"
    led = {e["panel"]: e for e in json.loads((d / "ledger.json").read_text())}
    kept = sorted(k["id"] for k in json.loads((d / "key.json").read_text()) if k["arm"] == "C" and k["id"][0] == "M" and led[k["panel"]]["old_remains"])
    assert tuple(kept) == PHOTOS
    # the reading
    lab = {k: False for k in LAB} | {"pose_ok": True}
    r = {(i, a): dict(lab) for i in PHOTOS for a in HIDE}
    assert read(r)["reading"].startswith("UNDECIDED")
    for i in PHOTOS:
        r[i, "C"]["old_remains"] = r[i, "EL10"]["old_remains"] = r[i, "EL20"]["old_remains"] = True
    for i in PHOTOS[:12]:
        r[i, "Xo"]["look_wrong"] = r[i, "LE24"]["look_wrong"] = r[i, "LE20"]["look_wrong"] = True
    assert read(r)["reading"].startswith("NO PASS")
    for i in PHOTOS[:4]:
        r[i, "LE20"]["look_wrong"] = False
    assert read(r)["reading"].startswith("NO PASS")              # 4 to 0: p = .0625
    r[PHOTOS[4], "LE20"]["look_wrong"] = False
    assert read(r)["reading"].startswith("PASS: LE20")
    for i in PHOTOS[:4]:
        r[i, "LE20"]["degraded"] = True
    assert read(r)["reading"].startswith("NO PASS") and read(r)["arms"]["LE20"]["harm"] == ["degraded"]
    print("switch_test self-test OK")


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
