"""Rebuild E1b training scenes from their seeds, check them, and draw the frozen coarse drafts (map_design.md section 6).

The training set has no saved joints and no key from ID colour to part name. This runs the generator's own
`e1b_gen.one_sample()` again, unchanged, but hands it the saved images instead of rendering, so it takes seconds per
scene and no GPU. The rebuild is accepted only if it reproduces what was saved:
  record   : target, arm, object, poses, assets, HDRI, grip numbers, prompt equal meta.json
  after    : arm and object regions of the rebuilt map vs the saved map.png, IoU >= IOU_MIN each
  region   : the rebuilt R vs the saved R.png, IoU >= IOU_MIN (uses BOTH states and the recovered part key)
  before   : the old arm visible in the saved before ID image lies on the rebuilt old arm (share >= VISIBLE_MIN)
Nothing is written into the dataset folder.

    # Blender 5.2 / `bpy` 5.2.2 + MPFB2, where the training set was generated (same assets and HDRI folder)
    python bench/drafts_rebuild.py --data <training set> --hdri-dir <HDRIs> --pilot 20
    python bench/drafts_rebuild.py --data <training set> --hdri-dir <HDRIs> --ids sample_00012 ...
    python bench/drafts_rebuild.py --self-test
Writes <out>/scenes/<id>.json + .npz, <out>/checks.json, and for the accepted scenes sheet_<k>.png + audit.json.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafts as D  # noqa: E402
import e1b_gen as G  # noqa: E402

# set before the pilot (map_design.md): the scene bar is e3_map.py's builder bar
IOU_MIN, VISIBLE_MIN, MAX_REJECT = 0.98, 0.98, 0.05
PICK_SEED = 20261222
SAME = ("gen_version", "asset_version", "hdri", "pack_assets", "target", "arm", "object", "colour", "grip", "pose_before",
        "pose_after", "repose", "n_people", "res", "prompt", "grip_axis_m", "fingertip_contacts", "finger_penetration_m")
ARM = ("hand", "forearm", "upper_arm")


def read_manifest(d: Path):
    return [r for r in (json.loads(x) for x in (d / "manifest.jsonl").read_text().splitlines() if x.strip()) if r.get("ok")]


def pick(recs, n, seed=PICK_SEED):
    """n varied scenes: greedy on the rarest object / pose change / repose / people count so far."""
    pool = sorted(recs, key=lambda r: r["n"])
    random.Random(seed).shuffle(pool)
    tags = lambda r: (("o", r["object"]), ("p", r["pose_before"], r["pose_after"]), ("r", r["repose"]),  # noqa: E731
                      ("n", r["n_people"]), ("s", r["arm"]))
    seen, out = Counter(), []
    while pool and len(out) < n:
        best = max(pool, key=lambda r: sum(1 / (1 + seen[t]) for t in tags(r)))
        pool.remove(best)
        out.append(best)
        seen.update(tags(best))
    return sorted(out, key=lambda r: r["n"])


def colour_mask(path, colour):
    from PIL import Image  # noqa: PLC0415
    return (np.asarray(Image.open(path).convert("RGB")).astype(int) == np.array(colour)).all(-1)


def parts_mask(masks, inst, side, parts=ARM):
    """Union of the body and clothing masks of these parts (keys `inst.hand_L`, `inst.outfit.hand_L`)."""
    out = np.zeros(next(iter(masks.values())).shape, bool)
    for k, m in masks.items():
        if k.startswith(f"{inst}.") and k.split(".")[-1] in {f"{p}_{side}" for p in parts}:
            out |= m
    return out


def rebuild(rec, data: Path, args, tmp: Path):
    """Run one_sample() for this record with the renderer replaced by the saved images; returns everything captured."""
    import bpy  # noqa: PLC0415
    import e0_render as E0  # noqa: PLC0415
    sdir, cap = data / rec["id"], {"joints": {}}
    keep = {(E0, k): getattr(E0, k) for k in ("render_rgb", "render_id")}
    keep.update({(G, k): getattr(G, k) for k in ("build_scene", "make_prop", "finish")})

    def render_rgb(scene, path, samples):
        shutil.copy(sdir / {"before_rgb.png": "source.png", "after_rgb.png": "target.png"}[Path(path).name], path)

    def render_id(scene, objs_slots, pal, world, floor, path):          # called once per state, after posing
        state = Path(path).name.split("_")[0]
        shutil.copy(sdir / Path(path).name, path)
        cap["joints"][state] = G.joint_dump(cap["chars"], cap["cam"], scene)
        if state == "after":
            j = cap["joints"]["after"]
            p = j["persons"][cap["target"]]
            S = cap["side"]()
            cap["spec"] = D.make_spec(cap["cam"], scene, bpy.context.evaluated_depsgraph_get(), cap["root"].matrix_world,
                                      rec["object"], S, p["joints"], p["joints_2d"], j["camera"])

    def build_scene(rng, a, mp):
        out = keep[(G, "build_scene")](rng, a, mp)
        cap.update(cam=out[1], chars=out[2], target=out[5], side=lambda: rec["arm"])
        return out

    def make_prop(kind, colour, name):
        if kind != rec["object"]:
            raise RuntimeError(f"the seed gives {kind}, the record says {rec['object']}")
        out = keep[(G, "make_prop")](kind, colour, name)
        cap["root"] = out[0]
        return out

    def finish(out, r, states, pal, *rest):
        cap.update(states=states, pal=pal)
        return keep[(G, "finish")](out, r, states, pal, *rest)

    new = {"render_rgb": render_rgb, "render_id": render_id, "build_scene": build_scene, "make_prop": make_prop,
           "finish": finish}
    a = argparse.Namespace(out=str(tmp), res=max(rec["res"]), samples=1, seed=args.seed, p_no_repose=args.p_no_repose,
                           assets=args.assets, hdri_dir=args.hdri_dir, only_object=None)
    try:
        for (mod, k) in keep:
            setattr(mod, k, new[k])
        cap["rec"] = G.one_sample(rec["n"], a, None)
    finally:
        for (mod, k), f in keep.items():
            setattr(mod, k, f)
    return cap


def compare(rec, cap, sdir: Path, tdir: Path):
    """The acceptance checks: saved files against the rebuilt ones."""
    from PIL import Image  # noqa: PLC0415
    norm = lambda v: json.loads(json.dumps(v))  # noqa: E731
    diff = [k for k in SAME if norm(rec.get(k)) != norm(cap["rec"].get(k))]
    iou = lambda p, q: round(float((p & q).sum() / max(1, (p | q).sum())), 4)  # noqa: E731
    both = lambda f, c: (colour_mask(sdir / f, c), colour_mask(tdir / f, c))  # noqa: E731
    R = [np.asarray(Image.open(d / "R.png").convert("L")) > 127 for d in (sdir, tdir)]
    keys, lb = G.decode(cap["states"]["before"]["id"], cap["pal"])
    S, inst = rec["arm"], rec["target"]
    want = {f"{p}_{S}" for p in ARM}
    vis = np.isin(lb, [i for i, k in enumerate(keys) if k.startswith(f"{inst}.") and k.split(".")[-1] in want])
    old = parts_mask(cap["states"]["before"]["masks"], inst, S)
    from e1_inpaint import disk_dilate  # noqa: PLC0415
    c = {"record_differs": diff, "iou_arm": iou(*both("map.png", G.MAP_ARM)), "iou_obj": iou(*both("map.png", G.MAP_OBJ)),
         "iou_R": iou(*R), "old_visible_px": int(vis.sum()),
         "old_on_rebuilt": round(float((vis & disk_dilate(old, 1)).sum() / vis.sum()), 4) if vis.any() else None}
    c["accepted"] = bool(not diff and min(c["iou_arm"], c["iou_obj"], c["iou_R"]) >= IOU_MIN
                         and (c["old_on_rebuilt"] is None or c["old_on_rebuilt"] >= VISIBLE_MIN))
    return c


def draft_inputs(rec, cap):
    """Everything the draft maps of this scene need, from the rebuilt geometry and the saved ID images."""
    from e1_inpaint import dilation_radius, disk_dilate  # noqa: PLC0415
    b, a, pal = cap["states"]["before"], cap["states"]["after"], cap["pal"]
    keys, lb = G.decode(b["id"], pal)
    _, la = G.decode(a["id"], pal)
    S, inst = rec["arm"], rec["target"]
    lab = lambda f: np.isin(lb, [i for i, k in enumerate(keys) if f(k)])  # noqa: E731
    leaves = ARM if rec["repose"] else ("hand",)             # the arm stays: only the open hand is replaced
    want = {f"{p}_{S}" for p in leaves}
    t_arm = parts_mask(a["masks"], inst, S)
    t_obj = np.zeros(t_arm.shape, bool)
    for k, m in a["masks"].items():
        if k.startswith("obj_1."):
            t_obj |= m
    old = parts_mask(b["masks"], inst, S)
    geom = lb != la
    H, W = old.shape
    near = disk_dilate(geom | old | t_arm | t_obj, dilation_radius(W, H))
    changed = geom | (G.shading_change(b["rgb"], a["rgb"]) & ~geom & ~near)                         # as e1b_gen.finish
    return {"old": old, "vis": lab(lambda k: k.startswith(f"{inst}.") and k.split(".")[-1] in want),
            "protected": lab(lambda k: k.startswith("char_") and not k.startswith(f"{inst}.")),
            "t_arm": t_arm, "t_obj": t_obj, "changed": changed}


def crop_check(rec, m, spec, sdir):
    """Does C's cached training crop cut the draft? (the cache is reused, map_design.md)"""
    from PIL import Image  # noqa: PLC0415

    import e1b_train as T  # noqa: PLC0415
    R = np.asarray(Image.open(sdir / "R.png").convert("L")) > 127
    rng = random.Random(f"{T.SEED}-{rec['id']}")
    x0, y0, x1, y1 = T.share_crop(R, T.draw_share(rng), rng)
    new, obj = D.draft(spec, R.shape, f"0-{rec['id']}")
    out = np.ones(R.shape, bool)
    out[y0:y1, x0:x1] = False
    return {"box": [int(v) for v in (x0, y0, x1, y1)],
            "draft_cut": round(float(((new | obj) & out).sum() / max(1, (new | obj).sum())), 4)}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="the training set folder (manifest.jsonl + sample_*/)")
    ap.add_argument("--hdri-dir", default="")
    ap.add_argument("--assets", choices=("pack", "synthetic"), default="pack")
    ap.add_argument("--seed", type=int, default=20261202, help="e1b_gen.py --seed of the training run")
    ap.add_argument("--p-no-repose", type=float, default=0.3)
    ap.add_argument("--pilot", type=int, default=0, help="pick this many varied scenes")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", type=Path, default=Path("runs/drafts_pilot"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if D.rule_sha() != D.RULE_SHA:
        raise SystemExit("the frozen drawing rule changed: run bench/drafts.py --self-test")
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    a.data, a.out = a.data.resolve(), a.out.resolve()
    a.hdri_dir = str(Path(a.hdri_dir).resolve()) if a.hdri_dir else ""
    if a.out == a.data or a.data in a.out.parents:
        raise SystemExit("--out must not be inside the dataset")
    tag, saved = f"{G.asset_version(a)} {G.GEN_VERSION}", (a.data / "asset_version.txt").read_text().strip()
    if tag != saved:
        raise SystemExit(f"the dataset is '{saved}', these arguments and this generator give '{tag}'")
    recs = read_manifest(a.data)
    todo = [r for r in recs if r["id"] in set(a.ids)] if a.ids else pick(recs, a.pilot or 20)
    (a.out / "scenes").mkdir(parents=True, exist_ok=True)
    checks, cases = [], []
    for rec in todo:
        with tempfile.TemporaryDirectory() as tmp:
            c = {"id": rec["id"], "object": rec["object"], "repose": rec["repose"]}
            try:
                cap = rebuild(rec, a.data, a, Path(tmp))
                c.update(compare(rec, cap, a.data / rec["id"], Path(tmp) / rec["id"]))
                m = draft_inputs(rec, cap)
                c.update(crop_check(rec, m, cap["spec"], a.data / rec["id"]))
            except Exception as e:  # noqa: BLE001
                import traceback  # noqa: PLC0415
                traceback.print_exc()
                c.update(accepted=False, error=repr(e))
        checks.append(c)
        print("CHECK", json.dumps(c), flush=True)
        if not c["accepted"]:
            continue
        spec = {"id": rec["id"], "repose": rec["repose"], "res": rec["res"], **cap["spec"]}
        (a.out / "scenes" / f"{rec['id']}.json").write_text(json.dumps(
            {**spec, "check": c, "rule_sha": D.RULE_SHA, "persons": {s: j["persons"] for s, j in cap["joints"].items()},
             "camera": cap["joints"]["after"]["camera"], "part_key": cap["pal"]}, indent=1))
        np.savez_compressed(a.out / "scenes" / f"{rec['id']}.npz", **m)
        cases.append(case(rec, spec, m, a.data / rec["id"]))
    ok = sum(c["accepted"] for c in checks)
    cut = [c["id"] for c in checks if c.get("draft_cut", 0) > 0]
    verdict = "MATCH" if len(checks) - ok <= MAX_REJECT * len(checks) else "NO MATCH: generate a new set with joint dumps"
    (a.out / "checks.json").write_text(json.dumps({"accepted": ok, "n": len(checks), "verdict": verdict,
                                                   "limits": [IOU_MIN, VISIBLE_MIN, MAX_REJECT], "draft_cut_by_crop": cut,
                                                   "scenes": checks}, indent=1))
    if cases:
        D.write_sheets(cases, a.out, 0)
    print(f"\n{ok}/{len(checks)} scenes rebuilt and accepted -> {verdict}")
    print(f"drafts cut by the training crop: {len(cut)} {cut}")


def case(rec, spec, m, sdir):
    from PIL import Image  # noqa: PLC0415
    im = lambda f: np.asarray(Image.open(sdir / f).convert("RGB"))  # noqa: E731
    R = np.asarray(Image.open(sdir / "R.png").convert("L")) > 127
    head = {"id": rec["id"], "object": rec["object"], "repose": rec["repose"],
            "pose": f"{rec['pose_before']}->{rec['pose_after']}"}
    return D.audit(head, spec, im("source.png"), im("target.png"), m["old"], m["vis"], m["protected"], m["t_arm"],
                   m["t_obj"], m["changed"], R, im("map.png"), 0)


def self_test():
    rng, recs = random.Random(1), []
    for n in range(300):
        rp = rng.random() > 0.3
        recs.append({"n": n, "id": f"sample_{n:05d}", "object": rng.choice(sorted(G.OBJECTS)), "pose_before": "down",
                     "pose_after": rng.choice(G.TARGET_POSES), "repose": rp, "n_people": rng.randint(2, 4),
                     "arm": rng.choice("LR")})
    p = pick(recs, 20)
    assert len({r["id"] for r in p}) == 20 and p == pick(recs[::-1], 20)
    assert {r["object"] for r in p} == set(G.OBJECTS) and 5 <= sum(not r["repose"] for r in p) <= 15
    ms = {"char_1.hand_L": np.eye(4, dtype=bool), "char_1.outfit.hand_L": np.fliplr(np.eye(4, dtype=bool)),
          "char_1.hand_R": np.ones((4, 4), bool), "char_12.hand_L": np.ones((4, 4), bool)}
    assert parts_mask(ms, "char_1", "L").sum() == 8, "body and clothing, one side, one person"
    print("drafts_rebuild self-test OK")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
