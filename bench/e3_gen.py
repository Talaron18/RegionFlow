"""E3r scene generator: E3 on renders, the full pipeline (MODERN_BASE_EVAL.md "E3r"; plan in
NEXT_STAGE.md §8). Blender 5.2 + MPFB2 or the `bpy` wheel:

    # on the user's machine (pack assets + HDRIs, as the E1b training set):
    python bench/e3_gen.py --out runs/e3/scenes --n 60 --assets pack --hdri-dir /data/scene
    # cloud smoke (synthetic assets):
    python bench/e3_gen.py --out <tmp> --n 3 --samples 8

One scene = one E1b hold scene (`e1b_gen.build_scene`, held-out seed): the target's arm is re-posed
(or already in place) and the hand closes on a new object. Rendered before / after from one
camera. Per scene, <out>/e3_NNN/:
  source.png target.png        before / after renders (after = the truth, judged as an arm)
  map.png R.png prompt.txt     E1b's renderer-side oracle R and map (reference only; the sitting's
                               oracle arm is built by `e3_map.py --truth`, same builder as the
                               pipeline arm)
  scene.blend slots.json       the scene in its BEFORE state + {object: {slot: part key}}, so the
                               map builder poses the same rig from the same start (aim_bone turns
                               from the current pose: replaying the RNG is not used)
  after_masks.npz              amodal masks of the target arm (body + sleeve) and the object, after
  scene.json                   graph, instruction, joints (world, before / after), camera, checks
The instruction names the person by position in the image ("the second person from the left"),
the object, the hand and the arm pose; the pipeline must find the person itself.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_gen as G  # noqa: E402

GEN_VERSION = "e3r-2026-12-08b"   # b: heads_in_frame (every person visible to the editors and the judge)
SEED = 20261209                       # ≠ E1b train 20261202 (val = --start 100000), ≠ E4j 20261208
# instruction wording per object (E1b's prompt phrases name grip parts: "the pole of a flag")
OBJ_WORDS = {"flag": "a small {c} flag", "umbrella": "an open {c} umbrella",
             "candle": "a tall lit white candle", "microphone": "a black handheld microphone",
             "bottle": "a {c} glass bottle", "balloon": "a round {c} balloon on a string",
             "ball": "a {c} ball", "book": "a closed {c} book", "mug": "a {c} mug"}
ARM_WORDS = {"raise": "with the arm raised up to the side", "high": "with the arm raised straight up",
             "chest": "with the arm bent in front of the chest",
             "side_low": "with the arm lowered at the side, slightly forward",
             "forward": "with the arm held out forward"}
ORDER_GAP = 0.03                     # heads closer than 3 % of the width in x: order not clear
FRAME_MARGIN = 0.02                  # every head / head top inside the image by 2 % of the width


def position_words(n):
    return {2: ["the person on the left", "the person on the right"],
            3: ["the person on the left", "the person in the middle", "the person on the right"],
            4: ["the person on the far left", "the second person from the left",
                "the second person from the right", "the person on the far right"]}[n]


def instruction(who, obj_kind, colour, side, pose_after):
    obj = OBJ_WORDS[obj_kind].format(c=colour)
    hand = "left" if side == "L" else "right"
    s = f"{who} holds {obj} in their {hand} hand, {ARM_WORDS[pose_after]}."
    return s[0].upper() + s[1:]


def one_scene(n, a):
    import bpy  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from e0_render import amodal_masks, palette, render_id, render_rgb  # noqa: PLC0415
    from e0_render import bone_head  # noqa: PLC0415
    rng = random.Random(a.seed * 1_000_003 + n)
    # --- as e1b_gen.one_sample (its draws, plus the pid shuffle below) ---
    scene, cam, chars, floor, world, tgt = G.build_scene(rng, a, None)
    near = min("lr", key=lambda x: (bone_head(chars[tgt]["rig"], f"hand_{x}") - cam.location).length)
    s = near if rng.random() < 0.8 else ("r" if near == "l" else "l")
    side = "L" if s == "l" else "R"
    obj_kind = rng.choice(sorted(G.OBJECTS))
    grip, phrase = G.OBJECTS[obj_kind]
    obj_col = rng.choice(sorted(G.COLOURS))
    root, parts = G.make_prop(obj_kind, obj_col, "obj_1")
    pose_after = rng.choice(G.POSES_FOR.get(obj_kind, G.TARGET_POSES))
    repose = rng.random() >= a.p_no_repose
    pose_before = rng.choice(("down", "down", "side_low", "chest")) if repose else pose_after
    if repose and pose_before == pose_after:
        pose_before = "down"
    for inst, c in chars.items():
        for ss in "lr":
            if inst == tgt and ss == s:
                continue
            G.pose_arm(c["rig"], ss, rng.choice(("down", "down", "down", "chest", "side_low")), rng)
    rig = chars[tgt]["rig"]
    objs_slots, meta = G.label(chars, parts, "obj_1")
    pal = dict(zip(sorted(meta), palette(len(meta))))
    sid = f"e3_{n:03d}"
    out = Path(a.out) / sid
    out.mkdir(parents=True, exist_ok=True)
    # --- ids by position in the image (pids shuffled; the order is the instruction's) ---
    insts = sorted(chars)
    pids = [f"p{i + 1}" for i in range(len(insts))]
    rng.shuffle(pids)
    pid_of = dict(zip(insts, pids))
    rec = {"id": sid, "n": n, "seed": a.seed, "gen_version": GEN_VERSION, "e1b_gen_version": G.GEN_VERSION,
           "asset_version": G.asset_version(a), "hdri": scene["e1b_hdri"],
           "pack_assets": {pid_of[k]: c.get("assets") for k, c in chars.items() if c.get("assets")},
           "target": pid_of[tgt], "arm": side, "object": obj_kind, "colour": obj_col, "grip": grip,
           "pose_before": pose_before, "pose_after": pose_after, "repose": repose,
           "n_people": len(chars), "res": [scene.render.resolution_x, scene.render.resolution_y]}
    states, dumps = {}, {}
    for state in ("before", "after"):
        if state == "before":
            G.pose_arm(rig, s, pose_before, rng, jitter=0.0)
            for ob, _ in parts:
                ob.hide_render = True
            root.location = (50, 50, -50)
            bpy.context.view_layer.update()
            dumps["before"] = G.joint_dump(chars, cam, scene)
            # the BEFORE scene, for the map builder (bpy relative paths kept as they are)
            (out / "slots.json").write_text(json.dumps(
                {"objects": {ob.name: {str(k): v for k, v in sl.items()} for ob, sl in objs_slots},
                 "prop_root": root.name, "prop_parts": [[ob.name, p] for ob, p in parts],
                 "rigs": {pid_of[i]: c["rig"].name for i, c in chars.items()},
                 "insts": {pid_of[i]: i for i in chars}, "camera": cam.name}, indent=1))
            bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"), copy=True)
        else:
            if repose:
                G.pose_arm(rig, s, pose_after, rng, jitter=0.1)
            bpy.context.view_layer.update()
            dumps["after_arm"] = G.joint_dump(chars, cam, scene)     # arm posed, hand still open
            for ob, _ in parts:
                ob.hide_render = False
            main = parts[0][0]
            rec["grip_axis_m"] = G.place_prop(rig, root, s, grip,
                                              {"ball": 0.115, "book": 0.02, "mug": 0.05}.get(obj_kind, 0),
                                              main=main, kind=obj_kind)
            bpy.context.view_layer.update()
            rec["fingertip_contacts"] = G.fingertip_contacts(rig, s, main,
                                                             tol=0.035 if obj_kind == "balloon" else 0.02)
            rec["finger_penetration_m"] = round(G.penetration(rig, s, main), 4)
            dumps["after"] = G.joint_dump(chars, cam, scene)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        render_rgb(scene, out / f"{state}_rgb.png", a.samples)
        render_id(scene, objs_slots, pal, world, floor, out / f"{state}_id.png")
        live = [(ob, sl) for ob, sl in objs_slots if not ob.hide_render]
        states[state] = {"masks": amodal_masks(live, cam, scene, dg),
                         "id": np.asarray(Image.open(out / f"{state}_id.png").convert("RGB")),
                         "rgb": np.asarray(Image.open(out / f"{state}_rgb.png").convert("RGB"))}
    # truth masks for the builder check (target arm incl. sleeves; object)
    arm_parts = (f"hand_{side}", f"forearm_{side}", f"upper_arm_{side}")
    am = states["after"]["masks"]
    H, W = states["after"]["rgb"].shape[:2]
    arm = np.zeros((H, W), bool)
    obj = np.zeros((H, W), bool)
    for k, m in am.items():
        if k.startswith(f"{tgt}.") and k.split(".")[-1] in arm_parts:
            arm |= m
        if k.startswith("obj_1."):
            obj |= m
    np.savez_compressed(out / "after_masks.npz", arm=arm, obj=obj)
    e1b = G.finish(out, dict(rec), states, pal, tgt, side, obj_kind, obj_col, phrase, chars)
    # --- graph, position order, instruction ---
    heads = {pid_of[i]: p["joints_2d"]["head"][0] / W for i, p in dumps["before"]["persons"].items()}
    order = sorted(heads, key=heads.get)
    gaps = np.diff(sorted(heads.values()))
    words = position_words(len(order))
    who = words[order.index(pid_of[tgt])]
    persons = {}
    for inst in insts:
        b, af = dumps["before"]["persons"][inst], dumps["after"]["persons"][inst]
        persons[pid_of[inst]] = {"inst": inst, "origin": b["origin"], "yaw": b["yaw"],
                                 "image_x": round(heads[pid_of[inst]], 3),
                                 "joints_before": b["joints"], "joints_after": af["joints"],
                                 "joints_after_arm": dumps["after_arm"]["persons"][inst]["joints"],
                                 "joints_2d_before": b["joints_2d"], "joints_2d_after": af["joints_2d"],
                                 "bone_lengths_before": b["bone_lengths"],
                                 "bone_lengths_after": af["bone_lengths"]}
    checks = dict(e1b["checks"])
    checks["order_clear"] = bool(len(gaps) == 0 or gaps.min() >= ORDER_GAP)
    # the position phrase must be resolvable from the image: everyone's head is in the picture
    mg = FRAME_MARGIN * W
    checks["heads_in_frame"] = all(
        p["in_front_of_camera"][k] and mg <= p["joints_2d"][k][0] <= W - mg and 0 <= p["joints_2d"][k][1] <= H
        for p in dumps["before"]["persons"].values() for k in ("head", "head_top"))
    rec.update(who=who, instruction=instruction(who, obj_kind, obj_col, side, pose_after),
               e1b_prompt=e1b["prompt"], persons=persons, order_left_to_right=order,
               camera=dumps["before"]["camera"], checks=checks, ok=all(checks.values()),
               R_frac=e1b["R_frac"])
    (out / "scene.json").write_text(json.dumps(rec, indent=1))
    for f in ("before_id.png", "after_id.png", "meta.json"):
        (out / f).unlink(missing_ok=True)
    return {k: rec[k] for k in ("id", "n", "target", "arm", "object", "pose_before", "pose_after",
                                "instruction", "checks", "ok")}


def main(argv):
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/e3/scenes")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--p-no-repose", type=float, default=0.3)
    ap.add_argument("--assets", choices=("synthetic", "pack"), default="synthetic")
    ap.add_argument("--hdri-dir", default="")
    a = ap.parse_args(argv)
    a.only_object = None
    a.out = str(Path(a.out).resolve())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    man = Path(a.out) / "manifest.jsonl"
    vf = Path(a.out) / "gen_version.txt"
    tag = f"{G.asset_version(a)} {GEN_VERSION} seed={a.seed}"
    if vf.exists() and vf.read_text().strip() != tag:
        raise SystemExit(f"{a.out} holds '{vf.read_text().strip()}', this run is '{tag}': use a new --out")
    vf.write_text(tag + "\n")
    prev = [json.loads(ln) for ln in man.read_text().splitlines() if ln.strip()] if man.exists() else []
    last = {r["n"]: r for r in prev}                     # the last record per scene counts
    done = {k for k, r in last.items() if "error" not in r}   # a crashed scene is tried again
    todo = [n for n in range(a.start, a.start + a.n) if n not in done]
    print(f"e3_gen {GEN_VERSION}: out {a.out}; {len(done)} scenes already done "
          f"({sum(r.get('ok', False) for r in last.values())} ok), "
          f"{sum('error' in r for r in last.values())} crashed earlier (retried); {len(todo)} to generate", flush=True)
    for n in todo:
        try:
            rec = one_scene(n, a)
        except Exception as e:  # noqa: BLE001
            import traceback  # noqa: PLC0415
            traceback.print_exc()
            rec = {"id": f"e3_{n:03d}", "n": n, "ok": False, "error": repr(e), "checks": {}}
        with man.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{rec['id']}: ok={rec['ok']} {rec.get('instruction', '')} "
              f"{ {k: v for k, v in rec.get('checks', {}).items() if not v} }", flush=True)
    last = {r["n"]: r for r in (json.loads(ln) for ln in man.read_text().splitlines() if ln.strip())}
    print(f"e3_gen done: {sum(r.get('ok', False) for r in last.values())} ok of {len(last)} in {man}", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
