"""E3r map builder (MODERN_BASE_EVAL.md "E3r"): from an arm and an object to R and the layout map,
in the scene's own 3D. Blender 5.2 or the `bpy` wheel; run where the scenes were generated.

    # oracle arm O + the builder check: the rendered "after" arm and object, through this builder
    python bench/e3_map.py --scenes runs/e3/scenes --truth
    # pipeline arm P: the parsed LLM answers (bench/e3_editor.py --import-answers ... --tag T)
    python bench/e3_map.py --scenes runs/e3/scenes --answers runs/e3/answers_T.jsonl --tag T

Per scene, loads scene.blend (the BEFORE state), poses the named person's named arm so the elbow
and wrist lie along the given directions (aim_bone from the saved pose, as the generator did),
places the named object in that hand with the generator's grip (`e1b_gen.place_prop`), and takes
amodal masks. Then, as the E1b-zero recipe without rendering the answer:
  R   = dilate(old arm ∪ new arm ∪ object, d = 1.5 % of the image diagonal)   (arm = body + sleeves)
  map = source outside R; inside R grey, object red, new arm / hand blue (`e1_inpaint.layout_map`)
Writes <scene>/R_<tag>.png and map_<tag>.png (tag "O" for --truth) and <scenes>/maps_<tag>.jsonl.
--truth also checks the builder: the new arm and object masks against the rendered after masks
(IoU, `after_masks.npz`); the pre-registered bar is IoU >= 0.98 on every scene used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_gen as G  # noqa: E402

WRAP_SIZE = {"ball": 0.115, "book": 0.02, "mug": 0.05}


def body_to_world(b, origin, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = b[0], -b[1]
    return np.array([c * lx - s * ly + origin[0], s * lx + c * ly + origin[1], b[2] + origin[2]])


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def build_one(sdir: Path, pid, side, obj_kind, E_w, W_w, tag):
    """Pose `pid`'s `side` arm toward world elbow / wrist points, put `obj_kind` in that hand,
    write R / map. Returns (record, new arm mask, object mask)."""
    import bpy  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from e0_render import aim_bone, amodal_masks, bone_head  # noqa: PLC0415
    from e1_inpaint import disk_dilate  # noqa: PLC0415
    sl = json.loads((sdir / "slots.json").read_text())
    bpy.ops.wm.open_mainfile(filepath=str(sdir / "scene.blend"))
    scene = bpy.context.scene
    cam = scene.camera
    objs_slots = [(bpy.data.objects[n], {int(k): v for k, v in m.items()}) for n, m in sl["objects"].items()]
    inst = sl["insts"][pid]
    rig = bpy.data.objects[sl["rigs"][pid]]
    s = side.lower()
    arm_parts = (f"hand_{side}", f"forearm_{side}", f"upper_arm_{side}")

    def masks():
        bpy.context.view_layer.update()
        live = [(ob, m) for ob, m in objs_slots if not ob.hide_render]
        return amodal_masks(live, cam, scene, bpy.context.evaluated_depsgraph_get())

    def arm_of(ms):
        out = None
        for k, m in ms.items():
            if k.startswith(f"{inst}.") and k.split(".")[-1] in arm_parts:
                out = m.copy() if out is None else out | m
        return out

    old = arm_of(masks())
    # pose: upper arm toward the elbow, forearm toward the wrist (directions only: lengths kept)
    S = bone_head(rig, f"upperarm_{s}")
    aim_bone(rig, f"upperarm_{s}", tuple(np.asarray(E_w) - np.array(S)))
    E_now = bone_head(rig, f"lowerarm_{s}")
    aim_bone(rig, f"lowerarm_{s}", tuple(np.asarray(W_w) - np.array(E_now)))
    # object: the scene's own prop when the kind matches (same mesh as the truth), else a new one
    grip = G.OBJECTS[obj_kind][0]
    root = bpy.data.objects[sl["prop_root"]]
    truth_kind = json.loads((sdir / "scene.json").read_text())["object"]
    if obj_kind == truth_kind:
        parts = [(bpy.data.objects[n], p) for n, p in sl["prop_parts"]]
        prefix = "obj_1."
    else:
        root.hide_render = True
        for n, _ in sl["prop_parts"]:
            bpy.data.objects[n].hide_render = True
        root, parts = G.make_prop(obj_kind, "grey", "obj_p")
        objs_slots.extend((ob, {0: f"obj_p.{p}"}) for ob, p in parts)
        prefix = "obj_p."
    for ob, _ in parts:
        ob.hide_render = False
    G.place_prop(rig, root, s, grip, WRAP_SIZE.get(obj_kind, 0), main=parts[0][0], kind=obj_kind)
    after = masks()
    new = arm_of(after)
    H, W = old.shape
    obj = np.zeros((H, W), bool)
    for k, m in after.items():
        if k.startswith(prefix):
            obj |= m
    d = int(round(G.D_FRAC * math.hypot(W, H)))
    R = disk_dilate(old | new | obj, d)
    src = np.asarray(Image.open(sdir / "source.png").convert("RGB"))
    mp = src.copy()
    mp[R] = G.MAP_GREY
    mp[obj & R] = G.MAP_OBJ
    mp[new & R] = G.MAP_ARM
    Image.fromarray(R.astype(np.uint8) * 255).save(sdir / f"R_{tag}.png")
    Image.fromarray(mp).save(sdir / f"map_{tag}.png")
    rec = {"id": sdir.name, "tag": tag, "person": pid, "side": side, "object": obj_kind,
           "R_frac": round(float(R.mean()), 4), "R_empty": bool(not R.any()),
           "object_px": int(obj.sum()), "arm_px": int(new.sum()),
           "fingertip_contacts": G.fingertip_contacts(rig, s, parts[0][0],
                                                      tol=0.035 if obj_kind == "balloon" else 0.02)}
    return rec, new, obj


def main(argv):
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="runs/e3/scenes")
    ap.add_argument("--truth", action="store_true", help="oracle arm O + the builder check")
    ap.add_argument("--answers", help="parsed answers jsonl (bench/e3_editor.py)")
    ap.add_argument("--tag")
    ap.add_argument("--ids", nargs="*", help="only these scene ids")
    a = ap.parse_args(argv)
    root = Path(a.scenes).resolve()
    tag = "O" if a.truth else a.tag
    if not tag:
        raise SystemExit("--tag is required with --answers")
    jobs = []
    if a.truth:
        for sd in sorted(p for p in root.iterdir() if (p / "scene.json").exists()):
            sc = json.loads((sd / "scene.json").read_text())
            j = sc["persons"][sc["target"]]["joints_after"]
            jobs.append((sd, sc["target"], sc["arm"], sc["object"], j[f"elbow_{sc['arm']}"],
                         j[f"wrist_{sc['arm']}"]))
    else:
        for ln in Path(a.answers).read_text().splitlines():
            r = json.loads(ln)
            sd = root / r["id"]
            p = r.get("parsed")
            if not p:                      # unparsed: no map, the case fails (scored by e3_editor)
                continue
            sc = json.loads((sd / "scene.json").read_text())
            P = sc["persons"][p["person"]]
            jobs.append((sd, p["person"], p["side"], p["object"], body_to_world(p["elbow"], P["origin"], P["yaw"]),
                         body_to_world(p["wrist"], P["origin"], P["yaw"])))
    if a.ids:
        jobs = [j for j in jobs if j[0].name in set(a.ids)]
    out = root / f"maps_{tag}.jsonl"
    out.write_text("")
    for sd, pid, side, kind, E, W in jobs:
        rec, new, obj = build_one(sd, pid, side, kind, E, W, tag)
        if a.truth:
            t = np.load(sd / "after_masks.npz")
            rec["iou_arm"] = round(iou(new, t["arm"]), 4)
            rec["iou_obj"] = round(iou(obj, t["obj"]), 4)
            from PIL import Image  # noqa: PLC0415
            Re = np.asarray(Image.open(sd / "R.png")) > 0
            rec["iou_R_vs_e1b"] = round(iou(np.asarray(Image.open(sd / f"R_{tag}.png")) > 0, Re), 4)
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))
    if a.truth:
        recs = [json.loads(ln) for ln in out.read_text().splitlines()]
        bad = [r["id"] for r in recs if min(r["iou_arm"], r["iou_obj"]) < 0.98]
        print(f"builder check: {len(recs) - len(bad)}/{len(recs)} scenes with arm and object IoU >= 0.98"
              + (f"; below: {bad}" if bad else ""))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
