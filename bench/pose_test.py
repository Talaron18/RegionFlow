"""Skeleton and grip test (MODERN_BASE_EVAL "Skeleton and grip test"): do better drafts give better shoulders and grips,
with the same E1b LoRA and no training? Photos: the 60 fresh moves, now development data.

  shoulder set : photos where the rule moves the shoulder by >= MIN_SHIFT upper-arm lengths. The old arm is hidden (as Xo) in
                 both arms, as a tool: a kept old arm would cover the shoulder.
     W : last night's draft        S : shoulder moved, arm follows (pose_rule).  Same wider R, prompt, seed.
  grip set     : all 16 photos with a book, ball, trophy or helmet. Nothing hidden.
     C : last night's draft, made again       G : the object moved so that the hand holds an edge, handle or bar
     G2: as G, but the map shows the object in front of the hand and only a thumb on top (descriptive).  All three: same R, crop, prompt, seed.

    python bench/pose_test.py --self-test
    python bench/pose_test.py --drafts                                # CPU: runs/pose_test/review_*.jpg, facts.json
    python bench/pose_test.py --freeze                                # CPU, once, after the drafts are approved
    python bench/pose_test.py --generate --lora /data/lora/e1b        # GPU: 1 check + the images; safe to run again
    python bench/pose_test.py --panels                                # blind panels; --score after the review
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

OUT, FIX = Path("runs/pose_test"), Path("bench/pose_fix.json")
MIN_SHIFT, MAX_OFF, MAX_ERR = 0.10, 0.25, 1.0
SHOULDER, GRIP = ("W", "S"), ("C", "G", "G2")
SEED_PANELS, N_AGAIN, N_TRUTH = 20261225, 3, 8
GLAB = ("grasp_ok", "object_ok", "old_remains", "degraded", "identity", "clean")
G_REPAIR, G_HARM, S_MIN = 8, 3, 6
TRUTH = ("e3_003", "e3_010", "e3_032", "e3_043", "e3_005", "e3_008", "e3_011", "e3_017")     # held books and balls, rendered
sha = R0.sha


def plan():
    """{id: {"case", "spec", "shoulder": facts or None, "grip": bool}} by rule; how an output looked plays no part."""
    cases, specs = R0.load()
    J, out, left = json.loads(P.JOINTS.read_text()), {}, {}
    for c in [c for c in cases if c["group"] == "move"]:
        i, j = c["id"], J.get(c["id"])
        f = P.move_shoulder(specs[i], j)[1] if j else None
        want = bool(f and abs(f["shift"]) >= MIN_SHIFT)
        ok = want and f["hand_vs_measured"] <= MAX_OFF and j["error"] <= MAX_ERR
        if want and not ok:
            left[i] = "measured joints disagree with the draft"
        grip = specs[i]["obj"]["kind"] in P.LARGE
        if ok or grip:
            out[i] = {"case": c, "spec": specs[i], "joints": j, "shoulder": f if ok else None, "grip": grip}
    return out, left


def fixes():
    return json.loads(FIX.read_text()) if FIX.exists() else {}


def disk(c, r, shape):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (x - c[0]) ** 2 + (y - c[1]) ** 2 <= r * r


def capsule(p, q, r, shape):
    n = max(2, int(math.dist(p, q) / max(1.0, r / 4)))
    m = np.zeros(shape, bool)
    for t in np.linspace(0, 1, n):
        m |= disk((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])), r, shape)
    return m


def shoulder_layers(e):
    """{W, S: layers}; both with the same R: both arms' regions plus the shoulder and the upper chest beside it."""
    from scipy import ndimage  # noqa: PLC0415
    c, spec, kp = e["case"], e["spec"], e["joints"]["kp"]
    new = P.move_shoulder(spec, e["joints"])[0]
    m = {"W": F.build(c, spec), "S": F.build(c, new)}
    shape, u = m["W"]["R"].shape, spec["arm"]["unit"]
    mid = [(kp["l_shoulder"][k] + kp["r_shoulder"][k]) / 2 for k in (0, 1)]
    head = disk([np.mean([kp[n][k] for n in ("nose", "l_ear", "r_ear")]) for k in (0, 1)], 0.5 * u, shape)
    patch = np.zeros(shape, bool)
    for s in (spec, new):
        p = s["arm"]["pts"][0]
        patch |= capsule(p, [p[k] + 0.5 * (mid[k] - p[k]) for k in (0, 1)], 0.30 * u, shape)
    keep = m["W"]["keep"] & m["S"]["keep"]
    R = m["W"]["R"] | m["S"]["R"] | (patch & ~head)
    hole, n = ndimage.label(~R)                                  # scraps of the old picture inside R go too
    size = np.bincount(hole.ravel(), minlength=n + 1)
    R = (R | ((hole > 0) & (size[hole] < (0.3 * u) ** 2))) & ~keep
    for q in m.values():
        q["R"] = R
        q["map"] = D.draft_maps(q["src"], R, q["new"], q["obj"], q["old"], u, keep)[0]
    return m


def grip_layers(e, fix=None):
    spec = P.grip_edge(e["spec"], FP.P[e["case"]["id"]][1])
    if fix:
        spec["obj"]["at"] = [spec["obj"]["at"][k] + fix.get("move", [0, 0])[k] for k in (0, 1)]
        spec["obj"].update({k: v for k, v in fix.items() if k in ("angle", "flip")})
    c0, g, a = F.build(e["case"], e["spec"]), F.build(e["case"], spec), spec["arm"]
    keep = c0["keep"] & g["keep"]
    R = (c0["R"] | g["R"]) & ~keep
    for q in (c0, g):
        q["R"] = R
        q["map"] = D.draft_maps(q["src"], R, q["new"], q["obj"], q["old"], a["unit"], keep)[0]
    h = dict(g)
    W, H, u = np.array(a["pts"][2], float), np.array(a["hand"], float), a["unit"]
    n = (H - W) / max(1e-6, np.linalg.norm(H - W))
    hand = capsule(W + n * 0.10 * u, H, 0.30 * u, g["R"].shape)
    front = g["obj"] & g["new"] & hand
    mp = g["map"].copy()
    mp[front & g["R"]] = E.MAP_OBJ
    o = np.array(spec["obj"]["at"], float) - P.hand_middle(spec)
    o = o / max(1e-6, np.linalg.norm(o))
    c = P.hand_middle(spec)
    thumb = capsule(c - o * 0.05 * u, c + o * 0.16 * u, 0.045 * u, g["R"].shape)
    mp[thumb & g["R"]] = E.MAP_ARM
    h["map"] = mp
    return {"C": c0, "G": g, "G2": h}


def layers(e):
    i, out = e["case"]["id"], {}
    if e["shoulder"]:
        out.update(shoulder_layers(e))
    if e["grip"]:
        out.update(grip_layers(e, fixes().get(i)))
    return out


def jobs():
    todo, left = plan()
    for i, e in todo.items():
        for arm, m in layers(e).items():
            win = R0.window(m)
            yield i, arm, e, m, win, R0.hidden(m, win, "Xo" if arm in SHOULDER else "C")[0]


def one_layers(i):
    return i, layers(plan()[0][i])


def all_layers(todo):
    from multiprocessing import Pool  # noqa: PLC0415
    with Pool(4) as p:
        return dict(p.map(one_layers, list(todo), chunksize=1))


def one_digest(i):
    e, out = plan()[0][i], {}
    for arm, m in layers(e).items():
        win = R0.window(m)
        cells = R0.hidden(m, win, "Xo" if arm in SHOULDER else "C")[0]
        h = hashlib.sha256(Path(e["case"]["image"]).read_bytes())
        for q in (m["map"][m["R"]], np.packbits(m["R"]), np.packbits(cells)):    # inside R only: JPEG pixels differ by library
            h.update(q.tobytes())
        out[f"{i} {arm}"] = {"inputs": h.hexdigest()[:16], "window": win, "hidden": int(cells.sum()),
                             "prompt": FP.prompt(i, e["spec"]["obj"]["kind"], "e1")}
    return out


def digest():
    from multiprocessing import Pool  # noqa: PLC0415
    with Pool(4) as p:
        r = p.map(one_digest, list(plan()[0]), chunksize=1)
    return json.loads(json.dumps({k: v for d in r for k, v in d.items()}))


def settings():
    z = json.loads(R0.FREEZE.read_text())
    return z["settings"], z["repo"]


def freeze(a):
    f = OUT / "freeze.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the inputs are frozen")
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the drawing rule changed")
    s, repo = settings()
    d = digest()
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"rule_sha": D.RULE_SHA, "settings": s, "repo": repo, "jobs": d}, indent=1))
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
    rec = {e["job"]: e for e in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    bad = []
    for k in z["jobs"]:
        i, arm = k.split()
        p = OUT / arm / f"{i}.png"
        if p.exists() and (k not in rec or rec[k]["freeze"] != fz or rec[k]["png"] != sha(p.read_bytes())):
            bad.append(str(p))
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

    def run(src, R, win, prompt, ref, cells):
        st.set_cells(cells)
        img = E.inpaint(pipe, src, R, win, prompt + s["suffix"], s["steps"], s["guidance"], seed=s["seed"], ref_map=ref)
        if st.calls != want:
            raise SystemExit(f"mask applied in {st.calls} attention calls, expected {want}")
        return img

    # this machine must still give last night's image
    cases, specs = R0.load()
    c = next(x for x in cases if x["id"] == "M003")
    m = F.build(c, specs["M003"])
    win = R0.window(m)
    img = run(m["src"], m["R"], win, FP.prompt("M003", specs["M003"]["obj"]["kind"], "e1"), m["grey"], R0.hidden(m, win, "Xo")[0])
    ref = np.asarray(Image.open(R0.OUT / "Xo" / "M003.png").convert("RGB"))
    diff = float(np.abs(img.astype(int) - ref.astype(int)).mean(-1)[m["R"]].mean())
    print(f"check: mean difference from last night's M003 inside R = {diff:.2f} (limit {R0.CHECK_LIMIT})")
    if diff > R0.CHECK_LIMIT:
        raise SystemExit("this machine no longer reproduces the logged output")
    me, log = sha(Path(__file__).read_bytes()), (OUT / "generate.jsonl").open("a")
    for i, arm, e, m, win, cells in jobs():
        k, path = f"{i} {arm}", OUT / arm / f"{i}.png"
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.fromarray(run(m["src"], m["R"], win, z["jobs"][k]["prompt"], m["map"], cells)).save(buf, "PNG")
        log.write(json.dumps({"job": k, "settings": s, "window": win, "hidden": int(cells.sum()), "script_sha": me, "repo": repo,
                              "freeze": fz, "png": sha(buf.getvalue())}) + "\n")
        log.flush()
        path.write_bytes(buf.getvalue())                       # after the log line, so no image exists without one
        print(f"  {k}: done")


# ---------------------------------------------------------------- sheets and panels
def tile(q, h):
    from PIL import Image  # noqa: PLC0415
    q = Image.fromarray(q) if isinstance(q, np.ndarray) else q
    return q.resize((max(1, int(q.width * h / q.height)), h))


def rowim(tiles, label, h):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    t = [tile(q, h) for q in tiles]
    o = Image.new("RGB", (max(900, sum(q.width + 6 for q in t)), h + 20), "white")
    ImageDraw.Draw(o).text((4, 4), label, fill=(0, 0, 0))
    x = 0
    for q in t:
        o.paste(q, (x, 20))
        x += q.width + 6
    return o


def stack(rows, path):
    from PIL import Image  # noqa: PLC0415
    o = Image.new("RGB", (max(q.width for q in rows), sum(q.height for q in rows)), "white")
    y = 0
    for q in rows:
        o.paste(q, (0, y))
        y += q.height
    o.save(path, quality=90)


def draft_row(i):
    e = plan()[0][i]
    L, rows = layers(e), []
    for name, arms in (("shoulder", SHOULDER), ("grip", GRIP)):
        if arms[0] not in L:
            continue
        x0, y0, x1, y1 = R0.window(L[arms[0]])
        f = e["shoulder"]
        lab = f"{i} {name}   " + (f"upper arm {f['old_elevation']} -> {f['new_elevation']} deg, shoulder moved {f['shift']:+.2f} upper-arm "
                                  f"lengths, {'the whole arm moves' if f['arm'] == 'whole' else 'the hand stays'}   source | W | S" if name == "shoulder" else "source | C | G | G2")
        ims = [L[arms[0]]["src"]] + [L[k]["map"] for k in arms]
        prob = []
        for k in ("G",) if name == "grip" else arms:
            sp = P.move_shoulder(e["spec"], e["joints"])[0] if k == "S" else e["spec"]
            prob += F.problems({**e["case"], "repose": False}, sp, L[k])
        rows.append((name, rowim([q[y0:y1, x0:x1] for q in ims], lab + ("   " + "; ".join(sorted(set(prob))) if prob else ""), 380), prob))
    return i, rows


def drafts(a):
    from multiprocessing import Pool  # noqa: PLC0415
    todo, left = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(4) as p:
        res = p.map(draft_row, list(todo), chunksize=1)
    for name in ("shoulder", "grip"):
        rows = [q for _, r in res for n, q, _ in r if n == name]
        for k in range(0, len(rows), 6):
            stack(rows[k:k + 6], OUT / f"review_{name}_{k // 6 + 1}.jpg")
    facts = {i: {"shoulder": e["shoulder"], "grip": e["grip"]} for i, e in todo.items()}
    (OUT / "facts.json").write_text(json.dumps({"photos": facts, "left_out": left, "lift": dict(zip(map(str, P.ELEV), P.LIFT))}, indent=1))
    print(f"shoulder {sum(bool(e['shoulder']) for e in todo.values())}, grip {sum(e['grip'] for e in todo.values())}; left out: {left}")
    for i, r in res:
        for n, _, pr in r:
            if pr:
                print(i, n, sorted(set(pr)))


def panels(a):
    from PIL import Image  # noqa: PLC0415
    z, fz = frozen()
    logged(z, fz)
    d = OUT / "blind"
    if (d / "ledger.json").exists():
        raise SystemExit("a sitting exists; not overwriting it")
    miss = [k for k in z["jobs"] if not (OUT / k.split()[1] / f"{k.split()[0]}.png").exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:4]} ... ({len(miss)})")
    todo, _ = plan()
    L = all_layers(todo)
    img = lambda p: np.asarray(Image.open(p).convert("RGB"))  # noqa: E731
    out = {}
    for k in z["jobs"]:
        i, arm = k.split()
        out[i, arm], m = img(OUT / arm / f"{i}.png"), L[i][arm]
        if (out[i, arm][~m["R"]] != m["src"][~m["R"]]).any():
            raise SystemExit(f"{k}: an output differs from its source outside R")
    rng = random.Random(SEED_PANELS)
    d.mkdir(parents=True, exist_ok=True)
    led, key = {"grip": [], "shoulder": []}, {"grip": [], "shoulder": []}
    G = [(i, arm) for i, e in todo.items() if e["grip"] for arm in GRIP] + [(t, "truth") for t in TRUTH]
    rng.shuffle(G)
    for n, (i, arm) in enumerate(G):
        pid = f"grip_{n:03d}"
        if arm == "truth":
            s = Path("runs/e3/scenes") / i
            src, o, q = img(s / "source.png"), img(s / "target.png"), img(s / "map.png").astype(int)
            hit = (q[..., 0] > 170) & (q[..., 1] < 90) & (q[..., 2] < 90)
            w, task = E.crop_window([hit], hit.shape), "person holding a book" if i in TRUTH[:4] else "person holding a ball"
        else:
            src, o, w = L[i]["G"]["src"], out[i, arm], R0.window(L[i]["G"])
            task = f"{todo[i]['case']['target']} -> {FP.OBJ[todo[i]['spec']['obj']['kind']]}"
        x0, y0, x1, y1 = (int(v) for v in w)
        stack([rowim([src, o], f"{pid}   {task}      source, output", 480), rowim([q[y0:y1, x0:x1] for q in (src, o)], "crop", 640)], d / f"{pid}.jpg")
        led["grip"].append({"panel": pid, "task": task, **{k: None for k in GLAB}, "notes": ""})
        key["grip"].append({"panel": pid, "id": i, "arm": arm})
    S = [i for i, e in todo.items() if e["shoulder"]]
    first = {i: rng.sample(["W", "S"], 2) for i in S}
    T = [(i, first[i], False) for i in S]
    rng.shuffle(T)
    T += [(i, first[i][::-1], True) for i, _, _ in rng.sample(T[:len(T) // 2], N_AGAIN)]    # again, A and B swapped, at the end
    for n, (i, ab, again) in enumerate(T):
        pid, m, u = f"shoulder_{n:03d}", L[i]["W"], todo[i]["spec"]["arm"]["unit"]
        ab = [(x, out[i, x]) for x in ab]
        p, (H, W) = todo[i]["spec"]["arm"]["pts"][0], m["R"].shape
        x0, x1 = max(0, int(p[0] - 1.7 * u)), min(W, int(p[0] + 1.7 * u))
        y0, y1 = max(0, int(p[1] - 1.5 * u)), min(H, int(p[1] + 1.9 * u))
        stack([rowim([m["src"], ab[0][1], ab[1][1]], f"{pid}   {todo[i]['case']['target']}      source, A, B", 420),
               rowim([q[y0:y1, x0:x1] for q in (m["src"], ab[0][1], ab[1][1])], "shoulder: source, A, B", 640)], d / f"{pid}.jpg")
        led["shoulder"].append({"panel": pid, "better": None, "A_identity": None, "B_identity": None, "A_degraded": None,
                                "B_degraded": None, "notes": ""})
        key["shoulder"].append({"panel": pid, "id": i, "A": ab[0][0], "B": ab[1][0], "again": again})
    (d / "ledger.json").write_text(json.dumps(led, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(G)} grip and {len(T)} shoulder panels -> {d}. Grip labels: true / false. better: \"A\", \"B\" or \"same\"")


def read_grip(r):
    """r: {(id, arm): labels} for arms C, G, G2; the registered reading of G against C."""
    ids = sorted({i for i, _ in r})
    n = lambda k, a: sum(bool(r[i, a][k]) for i in ids)  # noqa: E731
    b = sum(r[i, "G"]["grasp_ok"] and not r[i, "C"]["grasp_ok"] for i in ids)
    c = sum(r[i, "C"]["grasp_ok"] and not r[i, "G"]["grasp_ok"] for i in ids)
    p = E.sign_p(b, c)
    harm = [k for k in ("old_remains", "degraded", "identity") if n(k, "G") - n(k, "C") > G_HARM]
    harm += [k for k in ("object_ok", "clean") if n(k, "C") - n(k, "G") > (1 if k == "object_ok" else 0)]
    ok = b - c >= G_REPAIR and p <= 0.05
    return {"b": b, "c": c, "p": p, "counts": {k: {a: n(k, a) for a in GRIP} for k in GLAB},
            "reading": "NO PASS: grips are left to training on real photos" if not ok else
            f"PASS, NOT ADOPTED: {', '.join(harm)}" if harm else "PASS"}


def read_shoulder(v, again="", harm=None):
    """v: list of "S" / "W" / "same", one per photo (first showing); again: how many repeated pairs got the same answer."""
    s, w = v.count("S"), v.count("W")
    p = E.sign_p(s, w)
    bad = [k for k, (a, b) in (harm or {}).items() if b - a > G_HARM]
    ok = s + w >= S_MIN and p <= 0.05 and s >= 2 * w
    return {"S": s, "W": w, "same": v.count("same"), "p": p, "repeated_pairs_agree": again, "harm_W_S": harm,
            "reading": ("UNDECIDED: too few visible differences" if s + w < S_MIN else "NO PASS: moving the shoulder in the draft is not enough")
            if not ok else f"PASS, NOT ADOPTED: {', '.join(bad)}" if bad else "PASS"}


def score(a):
    d = OUT / "blind"
    led, key = json.loads((d / "ledger.json").read_text()), json.loads((d / "key.json").read_text())
    for g in ("grip", "shoulder"):
        if [e["panel"] for e in led[g]] != [k["panel"] for k in key[g]]:
            raise SystemExit(f"{g}: ledger and key do not hold the same panels")
    bad = [e["panel"] for e in led["grip"] if any(not isinstance(e[k], bool) for k in GLAB)]
    bad += [e["panel"] for e in led["shoulder"] if e["better"] not in ("A", "B", "same") or
            any(not isinstance(e[f"{x}_{k}"], bool) for x in "AB" for k in ("identity", "degraded"))]
    if bad:
        raise SystemExit(f"labels missing in {len(bad)} panels: {bad[:5]}")
    r = {(k["id"], k["arm"]): e for e, k in zip(led["grip"], key["grip"])}
    truth = [r[t, "truth"]["grasp_ok"] for t in TRUTH]
    g = read_grip({k: v for k, v in r.items() if k[1] != "truth"})
    g["truth_grasp_ok"] = f"{sum(truth)}/{len(truth)}"
    if sum(truth) < len(truth) - 1:
        g["reading"] = "LABEL NOT RELIABLE: real contact grips were rejected. " + g["reading"]
    v, rep, harm = {}, [], {"identity": [0, 0], "degraded": [0, 0]}
    for e, k in zip(led["shoulder"], key["shoulder"]):
        ans = "same" if e["better"] == "same" else k[e["better"]]
        if k["again"]:                                         # shown after all first showings
            rep.append(ans == v[k["id"]])
            continue
        v[k["id"]] = ans
        for x in "AB":
            for h in harm:
                harm[h][k[x] == "S"] += e[f"{x}_{h}"]
    out = {"grip": g, "shoulder": read_shoulder(list(v.values()), f"{sum(rep)}/{len(rep)}", harm)}
    (OUT / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def self_test():
    P.self_test()
    todo, _ = plan()
    assert sum(e["grip"] for e in todo.values()) == 16 and all(t for t in TRUTH) and len(TRUTH) == N_TRUTH
    e = todo["M011"]
    L = layers(e)
    assert set(L) == {"W", "S", "C", "G", "G2"} and (L["C"]["R"] == L["G"]["R"]).all() and (L["W"]["R"] == L["S"]["R"]).all() and (L["G"]["R"] == L["G2"]["R"]).all()
    for m in L.values():
        assert (m["map"][~m["R"]] == m["src"][~m["R"]]).all() and (m["old"] & ~m["R"]).sum() == 0
    assert (L["W"]["map"] != L["S"]["map"]).any() and (L["G"]["map"] != L["G2"]["map"]).any()
    assert (L["W"]["new"] == F.build(e["case"], e["spec"])["new"]).all() and (L["G"]["new"] == L["W"]["new"]).all()
    lab = {k: False for k in GLAB} | {"object_ok": True}
    r = {(n, x): dict(lab) for n in range(16) for x in GRIP}
    assert read_grip(r)["reading"].startswith("NO PASS")
    for n in range(7):
        r[n, "G"]["grasp_ok"] = True
    assert read_grip(r)["reading"].startswith("NO PASS")
    r[7, "G"]["grasp_ok"] = True
    assert read_grip(r)["reading"] == "PASS"
    for n in range(4):
        r[n, "G"]["identity"] = True
    assert "identity" in read_grip(r)["reading"]
    assert read_shoulder(["same"] * 14 + ["S"] * 5)["reading"].startswith("UNDECIDED")
    assert read_shoulder(["S"] * 6 + ["same"] * 8)["reading"] == "PASS"
    assert read_shoulder(["S"] * 8 + ["W"] * 6)["reading"].startswith("NO PASS")
    assert "identity" in read_shoulder(["S"] * 9, "", {"identity": [1, 5]})["reading"]
    print("pose_test self-test OK")


def main():
    ap = argparse.ArgumentParser()
    for f in ("self-test", "drafts", "freeze", "generate", "panels", "score", "offload"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--lora")
    ap.add_argument("--repo")
    a = ap.parse_args()
    for f in ("self_test", "drafts", "freeze", "generate", "panels", "score"):
        if getattr(a, f):
            return self_test() if f == "self_test" else globals()[f](a)
    ap.print_help()


if __name__ == "__main__":
    main()
