"""E5s — does a map-reading model's own loss pick the true map? (MODERN_BASE_EVAL.md "E5s";
rule written before any candidate was scored.)

The search route to parsing (NEXT_STAGE §3.3, route S): no parser is trained; for candidate graphs
G_1..G_K the detail model's denoising error on the image, given map(G_k), ranks them, and the lowest
is read as the parse. This only works if the loss depends on the map. E5s tests that on the 30 E3
render scenes, where the true after-state is known.

    # 1. candidates (CPU, Blender / bpy; the E3 map builder, scenes committed in runs/e3/scenes)
    python bench/e5s.py --build
    # 2. losses (GPU box), one run per model; same draws for every candidate and model
    python bench/e5s.py --score --model A --repo <klein-base-4B snapshot>
    python bench/e5s.py --score --model C --repo <snapshot> --lora <dir of the E1b LoRA>
    python bench/e5s.py --score --model D --repo <snapshot> --lora <dir of the E1d LoRA>
    # 3. the pre-registered reading (CPU)
    python bench/e5s.py --report

Candidates per scene (target person's named arm; the object is the scene's own prop in every one):
  T     the truth: the rendered after-joints (the builder's --truth path, not the generator's map.png)
  M     the other arm of the same person: elbow / wrist offsets from the shoulder mirrored (x -> -x
        in the body frame), the object in that hand
  U, W  the true arm swung about the shoulder by +40° / -40° about the body's left-right axis
        (forward-up / back-down); bone lengths kept by the builder
  P     the same arm of another person (nearest by image_x), the true offsets from their shoulder
Group S = {T, M, U, W}: the primary test (K = 4, chance 1/4). Group P = {T, P}: reported only.

Scoring, fixed: per scene and group one crop (the union of the group's R at the test's scale,
`share_crop(union, 0.06, Random(0))`, model area 1024²) and one scored token set (tokens touching the
union R, unweighted). Primary maps ("shared"): source outside the union, the WHOLE union grey, then each
candidate's object red and arm blue — so candidates differ only in where the arm and object are, not in
how much source is visible. Secondary ("own"): each candidate's builder map (own R), same crop and tokens.
Loss: the training loss (velocity ε − x0, `e1b_train.build_inputs`), target = the rendered after image,
prompt = the scene prompt + the map sentence; 8 draws per scene, σ at scheduler indices
(j + 0.5)·N/8, ε seeded by (scene, j): identical for every candidate and model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
SCENES = ROOT / "runs" / "e3" / "scenes"
CASES = ROOT / "runs" / "e3" / "cases.json"
OUT = ROOT / "runs" / "e5s"
SWING_DEG = 40.0
FAMS_S, FAMS_P = ("T", "M", "U", "W"), ("T", "P")
N_DRAWS = 8
SHARE = 0.06                    # the test's typical R share (e1b_train.SHARE_TEST_MEDIAN)
PASS_TOP1, ALPHA = 18, 0.05     # of 30; one-sided binomial vs 1/4
MODELS = ("A", "C", "D")


# ------------------------------------------------------------------ candidate geometry (pure) ---
def world_to_body(p, origin, yaw):
    d = np.asarray(p, float) - np.asarray(origin, float)
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    return np.array([lx, -ly, d[2]])


def body_to_world(b, origin, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = b[0], -b[1]
    return np.array([c * lx - s * ly + origin[0], s * lx + c * ly + origin[1], b[2] + origin[2]])


def rot_x(v, deg):
    """Rotate a body-frame vector about the body's left-right (x) axis; + swings forward-up."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]])


def other_side(side):
    return {"L": "R", "R": "L"}[side]


def candidates(scene):
    """{fam: (person, side, elbow_world, wrist_world)} for one scene.json."""
    tp, side = scene["target"], scene["arm"]
    P = scene["persons"][tp]
    o, y = P["origin"], P["yaw"]
    ja, jb = P["joints_after"], P["joints_before"]
    S = world_to_body(jb[f"shoulder_{side}"], o, y)
    e = world_to_body(ja[f"elbow_{side}"], o, y) - S
    w = world_to_body(ja[f"wrist_{side}"], o, y) - S
    out = {"T": (tp, side, np.asarray(ja[f"elbow_{side}"], float), np.asarray(ja[f"wrist_{side}"], float))}
    mir = np.array([-1.0, 1.0, 1.0])
    s2 = other_side(side)
    S2 = world_to_body(jb[f"shoulder_{s2}"], o, y)
    out["M"] = (tp, s2, body_to_world(S2 + e * mir, o, y), body_to_world(S2 + w * mir, o, y))
    for fam, deg in (("U", SWING_DEG), ("W", -SWING_DEG)):
        out[fam] = (tp, side, body_to_world(S + rot_x(e, deg), o, y), body_to_world(S + rot_x(w, deg), o, y))
    others = [q for q in scene["persons"] if q != tp]
    q = min(others, key=lambda k: (abs(scene["persons"][k]["image_x"] - P["image_x"]), k))
    Q = scene["persons"][q]
    Sq = world_to_body(Q["joints_before"][f"shoulder_{side}"], Q["origin"], Q["yaw"])
    out["P"] = (q, side, body_to_world(Sq + e, Q["origin"], Q["yaw"]), body_to_world(Sq + w, Q["origin"], Q["yaw"]))
    return out


def maps_for(od, src, grp, variant):
    """{fam: map array} for one scene folder. shared: source outside the group's union, the whole union
    grey, this candidate's object red and arm blue. own: the builder's own map (its own R), the same
    `layout_map` the builder applies (e3_map.build_one)."""
    from PIL import Image  # noqa: PLC0415
    from e1_inpaint import layout_map  # noqa: PLC0415
    union = np.asarray(Image.open(od / f"union_{grp}.png")) > 0
    out = {}
    for f in (FAMS_S if grp == "S" else FAMS_P):
        L = np.load(od / f"layers_{f}.npz")
        out[f] = layout_map(src, union if variant == "shared" else L["R"], {"new": L["new"], "obj": L["obj"]})
    return out


# ------------------------------------------------------------------ 1. build (bpy) ---
def build(a):
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    import e3_map  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    ids = json.loads(Path(a.cases).read_text())["ids"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for sid in ids:
        sd = Path(a.scenes) / sid
        sc = json.loads((sd / "scene.json").read_text())
        od = out / sid
        od.mkdir(exist_ok=True)
        src = np.asarray(Image.open(sd / "source.png").convert("RGB"))
        layers = {}
        for fam, (pid, side, E, W) in candidates(sc).items():
            tag = f"e5s_{fam}"
            rec, new, obj = e3_map.build_one(sd, pid, side, sc["object"], E, W, tag)
            R = np.asarray(Image.open(sd / f"R_{tag}.png")) > 0
            (sd / f"R_{tag}.png").replace(od / f"R_{fam}.png")   # the builder writes into the scene folder
            (sd / f"map_{tag}.png").unlink()                       # rebuilt from source + layers (maps_for)
            np.savez_compressed(od / f"layers_{fam}.npz", new=new, obj=obj, R=R)
            layers[fam] = {"new": new, "obj": obj, "R": R}
            rec.update(fam=fam)
            recs.append(rec)
        if a.truth_check:
            t = np.load(sd / "after_masks.npz")
            iou = e3_map.iou(layers["T"]["new"], t["arm"]), e3_map.iou(layers["T"]["obj"], t["obj"])
            recs[-len(layers):][0]["truth_iou"] = [round(float(x), 4) for x in iou]
        for grp, fams in (("S", FAMS_S), ("P", FAMS_P)):
            union = np.zeros(src.shape[:2], bool)
            for f in fams:
                union |= layers[f]["R"]
            Image.fromarray(union.astype(np.uint8) * 255).save(od / f"union_{grp}.png")
        print(sid, "built")
    (out / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"{len(ids)} scenes -> {out}")


# ------------------------------------------------------------------ 2. score (GPU) ---
def draws(n_train):
    return [int((j + 0.5) * n_train / N_DRAWS) for j in range(N_DRAWS)]


def noise_for(sid, j, shape):
    import torch  # noqa: PLC0415
    seed = int(hashlib.sha256(f"e5s-{sid}-{j}".encode()).hexdigest()[:8], 16)
    return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed))


def token_mask(union_crop, hw):
    from e1b_train import token_weights  # noqa: PLC0415
    return torch_bool(token_weights(union_crop, hw, 2.0) > 1.5)


def torch_bool(a):
    import torch  # noqa: PLC0415
    return torch.from_numpy(np.asarray(a).flatten())


def masked_mse(pred, target, mask):
    err = ((pred.float() - target.float()) ** 2).mean(-1)[0]      # (N,)
    return float(err[mask].mean())


def score_group(tr, encode, emb, sid, maps, target, src, mask, sig, tim, dev):
    """Loss per candidate per draw, with the same (σ, ε) for every candidate. `encode(img)` -> (128,h,w)
    latent; `maps` {fam: PIL image}; returns {fam: [loss per draw]}."""
    import torch  # noqa: PLC0415
    from e1b_train import build_inputs  # noqa: PLC0415
    x0, s = encode(target), encode(src)
    lat = {f: encode(m) for f, m in maps.items()}
    out = {f: [] for f in maps}
    for j, (sigma, t) in enumerate(zip(sig, tim)):
        eps = noise_for(sid, j, x0[None].shape).to(torch.bfloat16)
        for f in maps:
            kw, tgt, n_t = build_inputs({"target": x0, "source": s, "map": lat[f]}, emb, float(sigma), eps)
            kw = {k: (v.to(dev, torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                      else v.to(dev) if torch.is_tensor(v) else v) for k, v in kw.items()}
            kw["img_ids"], kw["txt_ids"] = kw["img_ids"].long(), kw["txt_ids"].long()
            with torch.no_grad():
                pred = tr(timestep=torch.tensor([float(t)], device=dev) / 1000, return_dict=False, **kw)[0][:, :n_t]
            out[f].append(masked_mse(pred, tgt.to(dev), mask.to(dev)))
    return out


def score(a):
    import torch  # noqa: PLC0415
    from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from e1_inpaint import MAP_SUFFIX  # noqa: PLC0415
    from e1b_train import AREA, model_hw, share_crop, to_tensor  # noqa: PLC0415
    from map_lora import is_gated, load_gated  # noqa: PLC0415
    if (a.model == "A") != (a.lora is None):
        raise SystemExit("--lora is required for C and D, and refused for A")
    if a.lora and (a.model == "D") != is_gated(a.lora):
        raise SystemExit(f"model {a.model} with {'a gated' if is_gated(a.lora) else 'an ungated'} LoRA: wrong dir")
    pipe = Flux2KleinPipeline.from_pretrained(a.repo, torch_dtype=torch.bfloat16)
    info = load_gated(pipe, a.lora) if a.model == "D" else (pipe.load_lora_weights(a.lora) if a.lora else None)
    pipe.to(a.device)
    tr = pipe.transformer
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(a.repo, subfolder="scheduler")
    n_train = sched.config.num_train_timesteps
    ks = draws(n_train)
    sig, tim = [float(sched.sigmas[k]) for k in ks], [float(sched.timesteps[k]) for k in ks]
    out = Path(a.out)
    ids = json.loads(Path(a.cases).read_text())["ids"]
    dst = out / f"scores_{a.model}.jsonl"
    dst.write_text("")
    for sid in ids:
        sd, od = Path(a.scenes) / sid, out / sid
        prompt = (sd / "prompt.txt").read_text().strip() + MAP_SUFFIX
        with torch.no_grad():
            emb = pipe.encode_prompt(prompt=prompt, device=pipe._execution_device)[0][0].to(torch.bfloat16)
        rec = {"id": sid, "model": a.model, "sigmas": sig, "groups": {}}
        for grp in ("S", "P"):
            union = np.asarray(Image.open(od / f"union_{grp}.png")) > 0
            box = share_crop(union, SHARE, random.Random(0))
            cw, ch = box[2] - box[0], box[3] - box[1]
            w, h = model_hw(cw, ch, AREA)

            def im(p):
                return Image.open(p).convert("RGB").crop(box).resize((w, h), Image.BICUBIC)

            def encode(img):
                x = to_tensor(img).to(pipe.vae.device, torch.bfloat16)
                with torch.no_grad():
                    return pipe._encode_vae_image(x, generator=None)[0].to(torch.bfloat16).cpu()
            mask = token_mask(union[box[1]:box[3], box[0]:box[2]], (w, h))
            tgt, src = im(sd / "target.png"), im(sd / "source.png")
            src_full = np.asarray(Image.open(sd / "source.png").convert("RGB"))
            g = {}
            for variant in ("shared", "own"):
                maps = {f: Image.fromarray(m).crop(box).resize((w, h), Image.NEAREST)
                        for f, m in maps_for(od, src_full, grp, variant).items()}
                g[variant] = score_group(tr, encode, emb, sid, maps, tgt, src, mask, sig, tim, a.device)
            rec["groups"][grp] = {"box": list(map(int, box)), "hw": [w, h], "tokens": int(mask.sum()), **g}
        with dst.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(sid, {grp: {f: round(float(np.mean(v)), 5) for f, v in rec["groups"][grp]["shared"].items()}
                    for grp in rec["groups"]})
    meta = {"model": a.model, "lora": a.lora, "repo": a.repo, "attn": info if a.model == "D" else "open",
            "draw_indices": ks, "n_train": n_train, "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}
    (out / f"scores_{a.model}.meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"-> {dst}")


# ------------------------------------------------------------------ 3. reading (pure) ---
def binom_tail(k, n, p):
    """P(X >= k), X ~ Bin(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def sign_p(b, c):
    """One-sided sign test: P(X >= b), X ~ Bin(b + c, 1/2)."""
    return binom_tail(b, b + c, 0.5) if b + c else 1.0


def top1(losses):
    """True iff T has the strictly lowest mean loss (ties count against T)."""
    m = {f: float(np.mean(v)) for f, v in losses.items()}
    return all(m["T"] < m[f] for f in m if f != "T")


def reading(hits_by_model, n):
    """hits_by_model {model: [bool per scene]} -> verdict text + per-model lines. Rule (E5s):
    a model is USABLE if top-1 >= 18/n and one-sided binomial p <= .05 vs 1/4; ABOVE-CHANCE if only
    the binomial holds; else AT-CHANCE. Route S survives if C or D is USABLE; it is KILLED if neither
    C nor D is above chance. Reading "learned map reading" needs C or D to beat A (sign test on
    discordant scenes, p <= .05); A passing alone means the signal needs no training."""
    lines, status = [], {}
    for m, h in hits_by_model.items():
        k = int(sum(h))
        p = binom_tail(k, n, 0.25)
        status[m] = "USABLE" if (k >= PASS_TOP1 and p <= ALPHA) else "ABOVE-CHANCE" if p <= ALPHA else "AT-CHANCE"
        lines.append(f"{m}: top-1 {k}/{n}, p = {p:.4f} vs 1/4 -> {status[m]}")
    trained = [m for m in ("C", "D") if m in status]
    if any(status[m] == "USABLE" for m in trained):
        verdict = "ROUTE S SURVIVES"
    elif all(status[m] == "AT-CHANCE" for m in trained):
        verdict = "KILL (route S closed; no bridge training on this evidence)"
    else:
        verdict = "WEAK (above chance, below 18/30): route S not usable as is; the bridge stays unstarted"
    if "A" in hits_by_model:
        for m in trained:
            b = sum(x and not y for x, y in zip(hits_by_model[m], hits_by_model["A"]))
            c = sum(y and not x for x, y in zip(hits_by_model[m], hits_by_model["A"]))
            lines.append(f"{m} vs A: {m} only {b}, A only {c}, sign p = {sign_p(b, c):.4f}"
                         + (" -> learned map reading" if sign_p(b, c) <= ALPHA else ""))
    return verdict, status, lines


def report(a):
    out = Path(a.out)
    hits, desc = {}, []
    for m in MODELS:
        f = out / f"scores_{m}.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()]
        hits[m] = [top1(r["groups"]["S"]["shared"]) for r in recs]
        n = len(recs)
        own = sum(top1(r["groups"]["S"]["own"]) for r in recs)
        pw = {fam: sum(np.mean(r["groups"]["S"]["shared"]["T"]) < np.mean(r["groups"]["S"]["shared"][fam]) for r in recs)
              for fam in FAMS_S[1:]}
        pp = sum(np.mean(r["groups"]["P"]["shared"]["T"]) < np.mean(r["groups"]["P"]["shared"]["P"]) for r in recs)
        desc.append(f"{m} (descriptive): T beats M {pw['M']}/{n}, U {pw['U']}/{n}, W {pw['W']}/{n}; "
                    f"group P: T beats P {pp}/{n}; own-map variant top-1 {own}/{n}")
    if not hits:
        raise SystemExit(f"no scores in {out}")
    n = len(next(iter(hits.values())))
    verdict, _, lines = reading(hits, n)
    txt = "\n".join([f"E5s (group S, shared maps, K = 4, n = {n})", *lines, *desc, f"VERDICT: {verdict}"])
    (out / "e5s_report.txt").write_text(txt + "\n")
    print(txt)


# ------------------------------------------------------------------ self-test (CPU) ---
def self_test():
    rng = np.random.default_rng(0)
    for _ in range(20):                                   # frames invert
        p, o, yaw = rng.normal(size=3), rng.normal(size=3), rng.uniform(-3, 3)
        assert np.allclose(body_to_world(world_to_body(p, o, yaw), o, yaw), p)
    v = np.array([0.0, 0.0, -0.3])                        # hanging arm swings forward with +deg
    assert rot_x(v, 40)[1] > 0 and np.isclose(np.linalg.norm(rot_x(v, 40)), 0.3)
    # the functions the map builder will see, on a scene from the repo when present
    sf = SCENES / "e3_002" / "scene.json"
    if sf.exists():
        sc = json.loads(sf.read_text())
        cs = candidates(sc)
        assert set(cs) == {"T", "M", "U", "W", "P"}
        tp, side = sc["target"], sc["arm"]
        P = sc["persons"][tp]
        S = np.asarray(P["joints_before"][f"shoulder_{side}"])
        for fam in ("U", "W"):                            # swing keeps distances from the shoulder
            for k, j in ((2, "elbow"), (3, "wrist")):
                assert np.isclose(np.linalg.norm(cs[fam][k] - S), np.linalg.norm(np.asarray(P["joints_after"][f"{j}_{side}"]) - S))
        assert cs["M"][1] != side and cs["P"][0] != tp
        assert np.allclose(cs["T"][2], P["joints_after"][f"elbow_{side}"])
    # reading rule
    assert abs(binom_tail(0, 30, 0.25) - 1.0) < 1e-12 and abs(binom_tail(13, 30, 0.25) - 0.0216) < 0.002
    assert binom_tail(12, 30, 0.25) > ALPHA >= binom_tail(13, 30, 0.25)   # above chance from 13/30
    v, st, _ = reading({"A": [False] * 30, "C": [True] * 18 + [False] * 12, "D": [False] * 30}, 30)
    assert v == "ROUTE S SURVIVES" and st["C"] == "USABLE" and st["D"] == "AT-CHANCE"
    v, *_ = reading({"C": [True] * 13 + [False] * 17, "D": [False] * 30}, 30)
    assert v.startswith("WEAK")
    v, *_ = reading({"C": [True] * 12 + [False] * 18, "D": [True] * 5 + [False] * 25}, 30)
    assert v.startswith("KILL")
    assert top1({"T": [1.0], "M": [2.0]}) and not top1({"T": [1.0], "M": [1.0]})
    # scoring path: identical maps give identical losses (shared draws), a tiny real Flux2 model
    import torch  # noqa: PLC0415
    from diffusers import Flux2Transformer2DModel  # noqa: PLC0415
    torch.manual_seed(0)
    tr = Flux2Transformer2DModel(patch_size=1, in_channels=128, out_channels=None, num_layers=1,
                                 num_single_layers=1, attention_head_dim=16, num_attention_heads=2,
                                 joint_attention_dim=32, timestep_guidance_channels=256,
                                 mlp_ratio=2.0, axes_dims_rope=(4, 4, 4, 4),
                                 guidance_embeds=False).to(torch.bfloat16)
    lat = {}

    def encode(img):                                     # stand-in VAE: a fixed latent per image name
        g = torch.Generator().manual_seed(int(hashlib.sha256(img.encode()).hexdigest()[:8], 16))
        return torch.randn((128, 4, 4), generator=g).to(torch.bfloat16)
    emb = torch.randn(8, 32).to(torch.bfloat16)
    mask = torch.zeros(16, dtype=torch.bool)            # 4x4 latent grid = 16 tokens
    mask[:5] = True
    res = score_group(tr, encode, emb, "x", {"T": "mapT", "M": "mapT", "U": "mapU"}, "tgt", "src",
                      mask, [0.3, 0.7], [300.0, 700.0], "cpu")
    assert res["T"] == res["M"] and res["T"] != res["U"], res
    assert len(res["T"]) == 2
    res2 = score_group(tr, encode, emb, "x", {"T": "mapT"}, "tgt", "src", mask, [0.3, 0.7], [300.0, 700.0], "cpu")
    assert res2["T"] == res["T"]                         # draws do not depend on the candidate set
    print("SELF-TEST OK")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--truth-check", action="store_true", default=True)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--repo")
    ap.add_argument("--lora")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scenes", default=str(SCENES))
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.self_test:
        self_test()
    elif a.build:
        build(a)
    elif a.score:
        if not (a.model and a.repo):
            raise SystemExit("--score needs --model and --repo")
        score(a)
    elif a.report:
        report(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main(sys.argv[1:])
