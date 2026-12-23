"""Wider-crop test (MODERN_BASE_EVAL "Wider crop for Xo"): if the model can see the person's OTHER arm while the old arm is
hidden, does it keep the look (sleeve, skin, build)? E1b LoRA, no training.
  Xo : last night's output (fresh_run)      Xw : the same draft, R, hidden arm, prompt and seed; the crop also holds the other arm

    python bench/crop_test.py --self-test
    python bench/crop_test.py --freeze                                # CPU, once
    python bench/crop_test.py --generate --lora /data/lora/e1b        # GPU: 1 check + the images; safe to run again
    python bench/crop_test.py --panels                                # blind panels; --score after the review
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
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
import pose_rule as P  # noqa: E402
from pose_test import rowim, stack  # noqa: E402

OUT = Path("runs/crop_test")
MIN_VIS, MAX_GROW, SEED_PANELS = 0.5, 2.0, 20261226
LAB = ("look_wrong", "detail_lost", "old_remains", "degraded", "pose_ok", "clean")
TRUTH = ("e3_003", "e3_005", "e3_010", "e3_011", "e3_032", "e3_043")        # the same person really re-posed, rendered
HARM = 4
sha = R0.sha


def wide(win, j, W, H):
    """The crop grown to hold the other arm's shoulder, elbow and wrist with a margin; None if the photo does not qualify."""
    if not j or j["error"] > 1:
        return None
    o, k = "r" if j["side"] == "l" else "l", j["kp"]
    q = [k[f"{o}_{n}"] for n in ("shoulder", "elbow", "wrist")]
    x0, y0, x1, y1 = win
    if min(p[2] for p in q) < MIN_VIS or all(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in q):
        return None
    m = 0.45 * max(math.dist(q[0][:2], q[1][:2]), 0.7 * math.dist(k["l_shoulder"][:2], k["r_shoulder"][:2]))
    w = (int(max(0, min([x0] + [p[0] - m for p in q]))), int(max(0, min([y0] + [p[1] - m for p in q]))),
         int(min(W, max([x1] + [p[0] + m for p in q]))), int(min(H, max([y1] + [p[1] + m for p in q]))))
    return w if (w[2] - w[0]) * (w[3] - w[1]) <= MAX_GROW * (x1 - x0) * (y1 - y0) else None


def plan():
    """[(case, spec, old window, wide window)] by rule from the source photo; how an output looked plays no part."""
    cases, specs = R0.load()
    J, z, out = json.loads(P.JOINTS.read_text()), json.loads(R0.FREEZE.read_text())["cases"], []
    for c in [c for c in cases if c["group"] == "move"]:
        win = tuple(z[c["id"]]["window"])
        w = wide(win, J.get(c["id"]), c["width"], c["height"])
        if w:
            out.append((c, specs[c["id"]], win, w))
    return out


def one(t):
    c, spec, _, w = t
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
        return dict(p.map(one, plan(), chunksize=1))


def freeze(a):
    f = OUT / "freeze.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the inputs are frozen")
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the drawing rule changed")
    z, d = json.loads(R0.FREEZE.read_text()), digest()
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"rule_sha": D.RULE_SHA, "settings": z["settings"], "repo": z["repo"], "jobs": d}, indent=1))
    print(f"frozen: {len(d)} images -> {f} ({sha(f.read_bytes())})")


def frozen():
    f = OUT / "freeze.json"
    if not f.exists():
        raise SystemExit("not frozen yet: --freeze first")
    z = json.loads(f.read_text())
    diff = [k for k, v in R0.used().items() if z["settings"].get(k) != v]
    if diff or D.rule_sha() != z["rule_sha"]:
        raise SystemExit(f"other settings or drawing rule than the frozen ones: {diff}")
    now = digest()
    bad = [k for k in set(now) | set(z["jobs"]) if now.get(k) != z["jobs"].get(k)]
    if bad:
        raise SystemExit(f"changed since the freeze: {sorted(bad)[:6]} ({len(bad)})")
    return z, sha(f.read_bytes())


def logged(z, fz):
    f = OUT / "generate.jsonl"
    rec = {e["id"]: e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = [i for i in z["jobs"] if (p := OUT / "Xw" / f"{i}.png").exists()
           and (i not in rec or rec[i]["freeze"] != fz or rec[i]["png"] != sha(p.read_bytes()))]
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
    st = e1k_isolate.install(pipe.transformer)
    want = 2 * s["steps"] * (len(pipe.transformer.transformer_blocks) + len(pipe.transformer.single_transformer_blocks))

    def run(m, win, prompt):
        st.set_cells(R0.hidden(m, win, "Xo")[0])
        img = E.inpaint(pipe, m["src"], m["R"], win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=m["grey"])
        if st.calls != want:
            raise SystemExit(f"mask applied in {st.calls} attention calls, expected {want}")
        return img

    todo = plan()
    c, spec, win, _ = todo[0]                                   # this machine must still give last night's Xo
    m = F.build(c, spec)
    ref = np.asarray(Image.open(R0.OUT / "Xo" / f"{c['id']}.png").convert("RGB"))
    diff = float(np.abs(run(m, win, z["jobs"][c["id"]]["prompt"]).astype(int) - ref.astype(int)).mean(-1)[m["R"]].mean())
    print(f"check: mean difference from last night's {c['id']} inside R = {diff:.2f} (limit {R0.CHECK_LIMIT})")
    if diff > R0.CHECK_LIMIT:
        raise SystemExit("this machine no longer reproduces the logged output")
    me, log = sha(Path(__file__).read_bytes()), (OUT / "generate.jsonl").open("a")
    (OUT / "Xw").mkdir(parents=True, exist_ok=True)
    for c, spec, _, w in todo:
        path = OUT / "Xw" / f"{c['id']}.png"
        if path.exists():
            continue
        buf = io.BytesIO()
        Image.fromarray(run(F.build(c, spec), w, z["jobs"][c["id"]]["prompt"])).save(buf, "PNG")
        log.write(json.dumps({"id": c["id"], "window": w, "settings": s, "script_sha": me, "repo": repo, "freeze": fz,
                              "png": sha(buf.getvalue())}) + "\n")
        log.flush()
        path.write_bytes(buf.getvalue())                        # after the log line, so no image exists without one
        print(f"  {c['id']}: done")


def panels(a):
    from PIL import Image  # noqa: PLC0415
    z, fz = frozen()
    logged(z, fz)
    d = OUT / "blind"
    if (d / "ledger.json").exists():
        raise SystemExit("a sitting exists; not overwriting it")
    miss = [i for i in z["jobs"] if not (OUT / "Xw" / f"{i}.png").exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    img = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    todo = {c["id"]: (c, spec, w) for c, spec, _, w in plan()}
    T = [(i, arm) for i in todo for arm in ("Xo", "Xw")] + [(t, "truth") for t in TRUTH]
    random.Random(SEED_PANELS).shuffle(T)
    d.mkdir(parents=True, exist_ok=True)
    led, key = [], []
    for n, (i, arm) in enumerate(T):
        pid = f"look_{n:03d}"
        if arm == "truth":
            s = Path("runs/e3/scenes") / i
            src, o, q = img(s / "source.png"), img(s / "target.png"), img(s / "map.png").astype(int)
            hit = (q[..., 2] > 170) & (q[..., 0] < 90) & (q[..., 1] < 120)
            w, task = E.crop_window([hit], hit.shape), "person holding an object"
        else:
            c, spec, w = todo[i]                                # the wide window for both arms, so the crop tells nothing
            src, o = img(c["image"]), img((R0.OUT / "Xo" if arm == "Xo" else OUT / "Xw") / f"{i}.png")
            if o.shape != src.shape:
                raise SystemExit(f"{i} {arm}: wrong size")
            task = f"{c['target']} -> {FP.OBJ[spec['obj']['kind']]}"
        x0, y0, x1, y1 = (int(v) for v in w)
        stack([rowim([src, o], f"{pid}   {task}      source, output", 480), rowim([q[y0:y1, x0:x1] for q in (src, o)], "crop", 640)], d / f"{pid}.jpg")
        led.append({"panel": pid, "task": task, **{k: None for k in LAB}, "notes": ""})
        key.append({"panel": pid, "id": i, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(T)} panels -> {d}. Every label true / false")


def read(r):
    """r: {(id, arm): labels} for Xo and Xw; the registered reading."""
    ids = sorted({i for i, _ in r})
    n = lambda k, a: sum(bool(r[i, a][k]) for i in ids)  # noqa: E731
    K = n("look_wrong", "Xo")
    b = sum(r[i, "Xo"]["look_wrong"] and not r[i, "Xw"]["look_wrong"] for i in ids)
    c = sum(r[i, "Xw"]["look_wrong"] and not r[i, "Xo"]["look_wrong"] for i in ids)
    p = E.sign_p(b, c)
    harm = [k for k in ("old_remains", "degraded") if n(k, "Xw") - n(k, "Xo") > HARM]
    harm += [k for k in ("pose_ok", "clean") if n(k, "Xo") - n(k, "Xw") > (HARM if k == "pose_ok" else 0)]
    ok = p <= 0.05 and 2 * (b - c) >= K
    return {"photos": len(ids), "K": K, "b": b, "c": c, "p": p, "counts": {k: [n(k, "Xo"), n(k, "Xw")] for k in LAB},
            "reading": "UNDECIDED: fewer than 5 wrong looks" if K < 5 else "NO PASS: a wider crop is not the fix; no more crop variants"
            if not ok else f"PASS WITH HARM: {', '.join(harm)}" if harm else "PASS"}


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
    good = sum(not r[t, "truth"]["look_wrong"] for t in TRUTH)
    out["truth_look_right"] = f"{good}/{len(TRUTH)}"
    if good < len(TRUTH) - 1:
        out["reading"] = "LABEL NOT RELIABLE: true re-posed people were called wrong. " + out["reading"]
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def self_test():
    kp = {"l_shoulder": [60, 40, 1], "r_shoulder": [40, 40, 1], "r_elbow": [35, 55, 1], "r_wrist": [35, 70, 1]}
    w = wide((50, 30, 90, 90), {"error": 0.2, "side": "l", "kp": kp}, 100, 100)
    assert w and w[0] < 35 and w[1:] == (30, 90, 90)
    assert wide((20, 20, 90, 90), {"error": 0.2, "side": "l", "kp": kp}, 100, 100) is None            # already inside
    kp["r_wrist"][2] = 0.1
    assert wide((50, 30, 90, 90), {"error": 0.2, "side": "l", "kp": kp}, 100, 100) is None            # hidden
    t = plan()
    assert len(t) == 43 and not {"M016", "M077", "M010", "M036"} & {c["id"] for c, *_ in t}
    c, spec, win, w = t[0]
    m = F.build(c, spec)
    assert w[0] <= win[0] and w[1] <= win[1] and w[2] >= win[2] and w[3] >= win[3]
    ys, xs = np.nonzero(m["R"])
    assert xs.min() >= w[0] and xs.max() < w[2] and ys.min() >= w[1] and ys.max() < w[3] and R0.hidden(m, w, "Xo")[0].any()
    lab = {k: False for k in LAB} | {"pose_ok": True}
    r = {(n, a): dict(lab) for n in range(43) for a in ("Xo", "Xw")}
    assert read(r)["reading"].startswith("UNDECIDED")
    for n in range(24):
        r[n, "Xo"]["look_wrong"] = True
        r[n, "Xw"]["look_wrong"] = n >= 11
    assert read(r)["reading"].startswith("NO PASS")
    r[11, "Xw"]["look_wrong"] = False
    assert read(r)["reading"] == "PASS"
    for n in range(5):
        r[n, "Xw"]["degraded"] = True
    assert "degraded" in read(r)["reading"]
    print("crop_test self-test OK")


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
