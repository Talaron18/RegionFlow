"""E0 — render smoke (NEXT_STAGE.md §4–5): one Blender scene -> RGB, exact part-ID map,
amodal part masks, 2D joints with visibility, part graph JSON, and one attach pair
(before / after `attach(prop, char_2.hand_l)` with a re-posed arm), from one camera.

Runs in Blender 5.2 with MPFB2 installed as an extension (checked: MPFB 2.0.18 source,
Blender 5.2.2 LTS as the `bpy` module, 2026-12-02):

    blender -b -P bench/e0_render.py -- --out runs/e0
    # or, with the bpy wheel:  python bench/e0_render.py --out runs/e0
    python bench/e0_check.py runs/e0          # CPU checks on what was written (no Blender)

Scene: 3 MPFB humans (game_engine rig), each with a synthetic shirt and trousers cut from
its own body mesh (separate skinned objects; MPFB's clothes need the separate
makehuman_system_assets pack — pass --clothes-pack to use it instead), one prop (a flag on a
pole). Pair: "before" = char_2 with arms down and no prop; "after" = char_2's left arm raised,
the flag's pole in char_2's left hand. Everything else identical.

Outputs in --out:
  before_rgb.png / after_rgb.png      Cycles render
  before_id.png / after_id.png        flat palette colours, 1 sample, box filter: exact IDs
  masks/<state>/<part>.png            amodal mask per part (all its triangles, rasterised)
  before_graph.json / after_graph.json  instances, parts, joints, edges
  palette.json                        part key -> sRGB colour
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ parts / palette ---
PART_OF_BONE = [  # first match wins; side from the _l / _r suffix (character's own side)
    (("thumb_", "index_", "middle_", "ring_", "pinky_", "hand_"), "hand"),
    (("lowerarm_",), "forearm"),
    (("upperarm_",), "upper_arm"),
    (("calf_",), "shin"),
    (("thigh_",), "thigh"),
    (("foot_", "ball_"), "foot"),
    (("head", "neck_"), "head"),
    (("spine_", "pelvis", "clavicle_", "root"), "torso"),
]
SIDED = {"hand", "forearm", "upper_arm", "shin", "thigh", "foot"}
CHAIN = [("hand", "forearm"), ("forearm", "upper_arm"), ("upper_arm", "torso"),
         ("foot", "shin"), ("shin", "thigh"), ("thigh", "torso"), ("head", "torso")]
JOINTS = {"shoulder": "upperarm_{s}", "elbow": "lowerarm_{s}", "wrist": "hand_{s}",
          "hip": "thigh_{s}", "knee": "calf_{s}", "ankle": "foot_{s}"}
CENTRE_JOINTS = {"neck": "neck_01", "head": "head"}


def part_of_bone(bone: str):
    b = bone.lower()
    side = "L" if b.endswith("_l") else "R" if b.endswith("_r") else ""
    for prefixes, part in PART_OF_BONE:
        if b.startswith(prefixes):
            return part, (side if part in SIDED else "")
    return None, ""


def palette(n: int):
    """n well-separated sRGB colours, never black (background) — 6 levels per channel."""
    lv = [40, 80, 125, 170, 215, 255]
    cols = [(r, g, b) for r in lv for g in lv for b in lv]
    rng = np.random.default_rng(0)
    rng.shuffle(cols)
    if n > len(cols):
        raise SystemExit(f"too many parts for the palette: {n}")
    return [tuple(int(v) for v in c) for c in cols[:n]]


def srgb_to_linear(c8):
    c = c8 / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# ------------------------------------------------------------------ blender helpers ---
def bpy_mods():
    import bpy  # noqa: PLC0415
    import addon_utils  # noqa: PLC0415
    return bpy, addon_utils


def enable_mpfb():
    bpy, addon_utils = bpy_mods()
    names = [m.__name__ for m in addon_utils.modules() if m.__name__.split(".")[-1] == "mpfb"]
    if not names:
        raise SystemExit("MPFB2 not found among installed add-ons / extensions")
    addon_utils.enable(names[0], default_set=True)
    base = names[0]
    get = lambda mod, key: getattr(sys.modules[f"{base}.{mod}"], key)  # noqa: E731
    return {"HumanService": get("services.humanservice", "HumanService"),
            "AssetService": get("services.assetservice", "AssetService"),
            "TargetService": get("services.targetservice", "TargetService"),
            "Props": get("entities.objectproperties", "HumanObjectProperties"), "module": base}


def bone_groups(obj, rig):
    """vertex-group index -> bone name, for groups named like a deform bone of rig."""
    bones = {b.name for b in rig.data.bones}
    return {g.index: g.name for g in obj.vertex_groups if g.name in bones}


def face_parts(obj, rig):
    """Dominant bone per face (summed vertex weights) -> (part, side). Faces outside the
    'body' group (MPFB helper geometry, hidden by its MASK modifier) get None."""
    me = obj.data
    gmap = bone_groups(obj, rig)
    body_idx = obj.vertex_groups["body"].index if "body" in obj.vertex_groups else None
    vw = []
    in_body = []
    for v in me.vertices:
        w = {}
        ib = body_idx is None
        for g in v.groups:
            if g.group in gmap and g.weight > 0:
                w[gmap[g.group]] = w.get(gmap[g.group], 0.0) + g.weight
            if g.group == body_idx and g.weight > 0:
                ib = True
        vw.append(w)
        in_body.append(ib)
    out = []
    for p in me.polygons:
        if not all(in_body[i] for i in p.vertices):
            out.append(None)
            continue
        tot = {}
        for i in p.vertices:
            for b, w in vw[i].items():
                tot[b] = tot.get(b, 0.0) + w
        if not tot:
            out.append(None)
            continue
        part, side = part_of_bone(max(tot, key=tot.get))
        out.append((part, side) if part else None)
    return out


def assign_part_slots(obj, parts_per_face, inst, look_mat):
    """One material slot per part key; face.material_index = slot; every slot shows
    look_mat for RGB. Returns {slot index: part key}."""
    keys = sorted({f"{inst}.{p}{'_' + s if s else ''}" for ps in parts_per_face if ps
                   for p, s in [ps]})
    obj.data.materials.clear()
    obj.data.materials.append(look_mat)          # slot 0: helpers / unlabelled
    slot = {}
    for k in keys:
        obj.data.materials.append(look_mat)
        slot[k] = len(obj.data.materials) - 1
    for poly, ps in zip(obj.data.polygons, parts_per_face):
        poly.material_index = slot[f"{inst}.{ps[0]}{'_' + ps[1] if ps[1] else ''}"] if ps else 0
    return {v: k for k, v in slot.items()}


def look(name, rgb, rough=0.6):
    bpy, _ = bpy_mods()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    return m


def emission(name, srgb8):
    bpy, _ = bpy_mods()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*[srgb_to_linear(c) for c in srgb8], 1.0)
    e.inputs["Strength"].default_value = 1.0
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
    return m


def cloth_from_body(body, rig, name, keep_parts, offset, mat):
    """A skinned garment cut from the body: faces whose dominant part is in keep_parts,
    pushed out along the rest normals, same vertex groups, same armature."""
    import bmesh  # noqa: PLC0415
    bpy, _ = bpy_mods()
    fp = face_parts(body, rig)
    me = body.data.copy()
    me.name = name
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    kill = [f for f, ps in zip(bm.faces, fp) if not ps or ps[0] not in keep_parts]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    for v in bm.verts:
        v.co += v.normal * offset
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    for g in body.vertex_groups:            # same order -> deform weights stay valid
        ob.vertex_groups.new(name=g.name)
    body.users_collection[0].objects.link(ob)
    ob.parent = rig
    ob.matrix_parent_inverse = body.matrix_parent_inverse.copy()
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return ob


def aim_bone(rig, bone, direction):
    """Rotate pose bone about its head so its world-space y axis points along direction."""
    import mathutils  # noqa: PLC0415
    bpy, _ = bpy_mods()
    bpy.context.view_layer.update()
    pb = rig.pose.bones[bone]
    M = rig.matrix_world @ pb.matrix
    head = M.translation.copy()
    cur = (M.to_3x3() @ mathutils.Vector((0, 1, 0))).normalized()
    q = cur.rotation_difference(mathutils.Vector(direction).normalized())
    R = (mathutils.Matrix.Translation(head) @ q.to_matrix().to_4x4()
         @ mathutils.Matrix.Translation(-head))
    pb.matrix = rig.matrix_world.inverted() @ (R @ M)
    bpy.context.view_layer.update()


def bone_head(rig, bone):
    return (rig.matrix_world @ rig.pose.bones[bone].head).copy()


def bone_tail(rig, bone):
    return (rig.matrix_world @ rig.pose.bones[bone].tail).copy()


# ------------------------------------------------------------------ projection / masks ---
def project(cam, scene, depsgraph, pts):
    """world points (N,3) -> pixel coords (N,2) (origin top-left) and camera depth (N,)."""
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    P = np.array(cam.calc_matrix_camera(depsgraph, x=W, y=H))
    V = np.array(cam.matrix_world.inverted())
    h = np.c_[pts, np.ones(len(pts))] @ (P @ V).T
    ndc = h[:, :2] / h[:, 3:4]
    px = np.c_[(ndc[:, 0] + 1) / 2 * W, (1 - ndc[:, 1]) / 2 * H]
    return px, h[:, 3]


def amodal_masks(objs_slots, cam, scene, depsgraph):
    """{part key: bool HxW} from the evaluated triangles of each object, per material slot."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    W, H = scene.render.resolution_x, scene.render.resolution_y
    imgs = {}
    for ob, slots in objs_slots:
        ev = ob.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        co = np.array([ev.matrix_world @ v.co for v in me.vertices])
        px, z = project(cam, scene, depsgraph, co)
        for t in me.loop_triangles:
            key = slots.get(t.material_index)
            if key is None or (z[list(t.vertices)] <= 0).any():
                continue
            if key not in imgs:
                imgs[key] = Image.new("L", (W, H), 0)
            ImageDraw.Draw(imgs[key]).polygon([tuple(px[i]) for i in t.vertices], fill=255)
        ev.to_mesh_clear()
    return {k: np.asarray(v) > 0 for k, v in imgs.items()}


# ------------------------------------------------------------------ scene ---
def build(args):
    bpy, _ = bpy_mods()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mp = enable_mpfb()
    HS = mp["HumanService"]
    scene = bpy.context.scene
    chars = {}
    shirt_cols = [(0.08, 0.25, 0.75), (0.85, 0.55, 0.05), (0.15, 0.55, 0.25)]
    trouser_cols = [(0.12, 0.12, 0.14), (0.35, 0.3, 0.25), (0.2, 0.22, 0.4)]
    xs = [-0.75, 0.0, 0.75]
    genders = [0.0, 1.0, 0.5]
    for k in range(3):
        inst = f"char_{k + 1}"
        body = HS.create_human()
        try:
            mp["Props"].set_value("gender", genders[k], entity_reference=body)
            mp["TargetService"].reapply_macro_details(body)
        except Exception as e:  # noqa: BLE001
            print(f"  {inst}: macro change skipped ({e})")
        rig = HS.add_builtin_rig(body, "game_engine")
        rig.name, body.name = f"{inst}.rig", f"{inst}.body"
        rig.location = (xs[k], 0.15 * abs(k - 1), 0)
        rig.rotation_euler = (0, 0, math.radians([12, 0, -12][k]))
        skin = look(f"{inst}.skin", (0.8, 0.6, 0.5), 0.5)
        if args.clothes_pack:
            AS = mp["AssetService"]
            for fname in args.clothes_pack.split(","):
                p = AS.find_asset_absolute_path(fname, asset_subdir="clothes")
                if p is None:
                    raise SystemExit(f"clothes asset {fname} not found (install makehuman_system_assets)")
                HS.add_mhclo_asset(p, body, asset_type="Clothes")
            cloth_objs = [o for o in bpy.data.objects if o.parent == rig and o is not body]
        else:
            shirt = cloth_from_body(body, rig, f"{inst}.shirt", {"torso", "upper_arm", "forearm"},
                                    0.008, look(f"{inst}.shirt_mat", shirt_cols[k], 0.8))
            trousers = cloth_from_body(body, rig, f"{inst}.trousers", {"thigh", "shin"},
                                       0.009, look(f"{inst}.trousers_mat", trouser_cols[k], 0.8))
            cloth_objs = [shirt, trousers]
        chars[inst] = {"rig": rig, "body": body, "skin": skin, "cloth": cloth_objs}
    # prop: a flag on a pole, handle part = the pole
    bpy.ops.mesh.primitive_cylinder_add(radius=0.018, depth=0.9, location=(0, 0, 0))
    pole = bpy.context.active_object
    pole.name = "flag_1.pole"
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0.2, 0, 0.3))
    cloth = bpy.context.active_object
    cloth.name = "flag_1.cloth"
    cloth.scale = (0.38, 0.24, 1)          # plane is XY; after the x-rotation y becomes height
    cloth.rotation_euler = (math.radians(90), 0, 0)
    cloth.parent = pole
    pole.data.materials.append(look("flag_1.pole_mat", (0.55, 0.5, 0.45), 0.4))
    cloth.data.materials.append(look("flag_1.cloth_mat", (0.8, 0.05, 0.05), 0.7))
    # camera, light, world
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 42
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -4.3, 1.45)
    cam.rotation_euler = (math.radians(84), 0, 0)
    scene.camera = cam
    sun_d = bpy.data.lights.new("sun", "SUN")
    sun_d.energy = 3.0
    sun = bpy.data.objects.new("sun", sun_d)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(30))
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.6, 0.65, 1)
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor.data.materials.append(look("floor_mat", (0.4, 0.4, 0.38), 0.9))
    scene.render.resolution_x, scene.render.resolution_y = args.res_x, args.res_y
    scene.render.resolution_percentage = 100
    scene.render.engine = "CYCLES"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    return scene, cam, chars, {"pole": pole, "cloth": cloth}, floor, world


def label_scene(chars, prop):
    """Slots per part on every labelled object. Returns [(obj, {slot: key})], key->meta."""
    objs_slots, meta = [], {}
    for inst, c in chars.items():
        rig = c["rig"]
        for ob, kind in [(c["body"], "body")] + [(o, "cloth") for o in c["cloth"]]:
            mat = c["skin"] if kind == "body" else ob.data.materials[0]
            fp = face_parts(ob, rig)
            if kind == "cloth":
                garment = ob.name.split(".")[-1]
                fp = [(f"{garment}.{p[0]}", p[1]) if p else None for p in fp]
            slots = assign_part_slots(ob, fp, inst, mat)
            objs_slots.append((ob, slots))
            for key in slots.values():
                tail = key.split(".", 1)[1]
                garment, part = (tail.split(".", 1) if kind == "cloth" else (None, tail))
                base, side = (part.rsplit("_", 1) if part.endswith(("_L", "_R")) else (part, ""))
                meta[key] = {"instance": inst, "kind": kind, "garment": garment,
                             "part": base, "side": side}
    for name, part in (("pole", "handle"), ("cloth", "cloth")):
        ob = prop[name]
        key = f"flag_1.{part}"
        objs_slots.append((ob, {0: key}))
        meta[key] = {"instance": "flag_1", "kind": "prop", "garment": None, "part": part, "side": ""}
    return objs_slots, meta


# ------------------------------------------------------------------ renders ---
def render_rgb(scene, path, samples):
    bpy, _ = bpy_mods()
    scene.cycles.samples = samples
    scene.cycles.use_denoising = samples >= 16
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    scene.cycles.filter_width = 1.5
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in
        scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_id(scene, objs_slots, pal, world, floor, path):
    """Swap every labelled slot to its flat palette colour, everything else black."""
    bpy, _ = bpy_mods()
    saved = [(ob, [m for m in ob.data.materials]) for ob, _ in objs_slots]
    black = emission("id_black", (0, 0, 0))
    cache = {}
    for ob, slots in objs_slots:
        for i in range(len(ob.data.materials)):
            key = slots.get(i)
            if key is None:
                ob.data.materials[i] = black
            else:
                cache.setdefault(key, emission(f"id_{key}", pal[key]))
                ob.data.materials[i] = cache[key]
    floor_mat = floor.data.materials[0]
    floor.data.materials[0] = black
    bg = world.node_tree.nodes["Background"].inputs
    bg_saved = (tuple(bg["Color"].default_value), bg["Strength"].default_value)
    bg["Strength"].default_value = 0.0
    vt = scene.view_settings.view_transform
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
    scene.cycles.samples, scene.cycles.use_denoising = 1, False
    scene.cycles.pixel_filter_type, scene.cycles.filter_width = "BOX", 0.01
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    for ob, mats in saved:
        for i, m in enumerate(mats):
            ob.data.materials[i] = m
    floor.data.materials[0] = floor_mat
    bg["Color"].default_value, bg["Strength"].default_value = bg_saved
    scene.view_settings.view_transform = vt


# ------------------------------------------------------------------ graph ---
def joints(chars, cam, scene, depsgraph):
    import mathutils  # noqa: PLC0415
    W, H = scene.render.resolution_x, scene.render.resolution_y
    out = []
    for inst, c in chars.items():
        rig = c["rig"]
        owned = {c["body"].name} | {o.name for o in c["cloth"]}
        names = {f"{j}_{s}": b.format(s=s.lower()) for j, b in JOINTS.items() for s in "LR"}
        names.update(CENTRE_JOINTS)
        for jn, bone in names.items():
            if bone not in rig.pose.bones:
                continue
            p = bone_head(rig, bone)
            px, z = project(cam, scene, depsgraph, np.array([tuple(p)]))
            x, y = float(px[0, 0]), float(px[0, 1])
            in_frame = bool(z[0] > 0 and 0 <= x < W and 0 <= y < H)
            o = cam.matrix_world.translation
            d = (p - o)
            hit, loc, _, _, ob, _ = scene.ray_cast(depsgraph, o, d.normalized(), distance=d.length + 1.0)
            near_own = hit and ob is not None and ob.name in owned and (loc - p).length < 0.25
            out.append({"instance": inst, "joint": jn, "bone": bone, "xy": [round(x, 1), round(y, 1)],
                        "in_frame": in_frame, "visible": bool(in_frame and near_own),
                        "first_hit": ob.name if hit and ob is not None else None})
    return out


def graph(meta, pal, masks, idmap, jts, held):
    keys = sorted(meta)
    vis = {k: decode_mask(idmap, pal[k]) for k in keys}
    parts = []
    for k in keys:
        parts.append({"key": k, **meta[k], "colour": list(pal[k]),
                      "visible_px": int(vis[k].sum()),
                      "amodal_px": int(masks[k].sum()) if k in masks else 0})
    edges = []
    for k, m in meta.items():
        edges.append({"type": "part_of", "a": k, "b": m["instance"]})
        if m["kind"] == "body":
            for child, parent in CHAIN:
                if m["part"] == child:
                    pk = f"{m['instance']}.{parent}" + (f"_{m['side']}" if parent in SIDED else "")
                    if pk in meta:
                        edges.append({"type": "part_of", "a": k, "b": pk})
        if m["kind"] == "cloth":
            bk = f"{m['instance']}.{m['part']}" + (f"_{m['side']}" if m["side"] else "")
            if bk in meta:
                edges.append({"type": "attached_to", "a": k, "b": bk})
    for a in keys:                      # a occludes b: a is seen where b's amodal mask is
        for b in keys:
            if a != b and b in masks and meta[a]["instance"] != meta[b]["instance"]:
                n = int((vis[a] & masks[b]).sum())
                if n >= 50:
                    edges.append({"type": "occludes", "a": a, "b": b, "px": n})
    for h, obj in held:
        edges.append({"type": "holds", "a": h, "b": obj})
    insts = sorted({m["instance"] for m in meta.values()})
    return {"instances": insts, "parts": parts, "joints": jts, "edges": edges}


def decode_mask(idmap, col, tol=3):
    return (np.abs(idmap.astype(int) - np.array(col)).max(axis=2) <= tol)


# ------------------------------------------------------------------ main ---
def pose_arms_down(rig):
    for s in "lr":
        side = 1 if s == "l" else -1
        aim_bone(rig, f"upperarm_{s}", (0.18 * side, 0.02, -1))
        aim_bone(rig, f"lowerarm_{s}", (0.08 * side, -0.12, -1))


def pose_raise_left(rig):
    aim_bone(rig, "upperarm_l", (0.8, -0.45, 0.35))
    aim_bone(rig, "lowerarm_l", (0.25, -0.35, 1.0))
    curl_fingers(rig, "l", 70)


def curl_fingers(rig, s, deg):
    """Close the hand around a pole: each finger segment rotated about its local x axis
    (MPFB game_engine rig; direction checked by eye on the render)."""
    import mathutils  # noqa: PLC0415
    bpy, _ = bpy_mods()
    for f in ("index", "middle", "ring", "pinky"):
        for n in ("01", "02", "03"):
            pb = rig.pose.bones.get(f"{f}_{n}_{s}")
            if pb is not None:
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = mathutils.Euler((math.radians(deg), 0, 0))
    for n in ("02", "03"):
        pb = rig.pose.bones.get(f"thumb_{n}_{s}")
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = mathutils.Euler((math.radians(deg / 2), 0, 0))
    bpy.context.view_layer.update()


def fist_axis(rig, s="l"):
    """Grip centre and pole direction for a curled hand: centre = mean of the middle-phalanx
    heads and fingertip tails of index..pinky; direction = the knuckle line (index_01 head ->
    pinky_01 head), oriented upward. A pole along this line through this centre lies inside
    the fist."""
    fingers = ("index", "middle", "ring", "pinky")
    pts = [bone_head(rig, f"{f}_02_{s}") for f in fingers] + \
          [bone_tail(rig, f"{f}_03_{s}") for f in fingers]
    c = sum(pts, pts[0] * 0) / len(pts)
    d = (bone_head(rig, f"pinky_01_{s}") - bone_head(rig, f"index_01_{s}")).normalized()
    if d.z < 0:
        d = -d
    return c, d


def roll_hand_upright(rig, s="l"):
    """Roll the hand about its own bone axis so the knuckle line points as close to world up
    as the bone axis allows (an upright pole held in a raised hand)."""
    import mathutils  # noqa: PLC0415
    bpy, _ = bpy_mods()
    pb = rig.pose.bones[f"hand_{s}"]
    M = rig.matrix_world @ pb.matrix
    a = (M.to_3x3() @ mathutils.Vector((0, 1, 0))).normalized()          # bone axis
    _, d = fist_axis(rig, s)
    up = mathutils.Vector((0, 0, 1))
    dp, upp = d - a * d.dot(a), up - a * up.dot(a)
    if dp.length < 1e-6 or upp.length < 1e-6:
        return
    ang = dp.normalized().angle(upp.normalized())
    if dp.cross(upp).dot(a) < 0:
        ang = -ang
    head = M.translation.copy()
    R = (mathutils.Matrix.Translation(head) @ mathutils.Matrix.Rotation(ang, 4, a)
         @ mathutils.Matrix.Translation(-head))
    pb.matrix = rig.matrix_world.inverted() @ (R @ M)
    bpy.context.view_layer.update()


def place_in_hand(rig, pole, s="l"):
    """Pole through the fist along the knuckle line; returns the grip record (distance from
    the pole axis to the fist centre, in metres) for the graph."""
    import mathutils  # noqa: PLC0415
    bpy, _ = bpy_mods()
    bpy.context.view_layer.update()
    roll_hand_upright(rig, s)
    c, d = fist_axis(rig, s)
    pole.parent = None
    pole.rotation_mode = "QUATERNION"
    pole.rotation_quaternion = mathutils.Vector((0, 0, 1)).rotation_difference(d)
    pole.location = c + d * 0.25            # most of the pole (and the flag) above the hand
    bpy.context.view_layer.update()
    m = pole.matrix_world.copy()
    pole.parent = rig
    pole.parent_type = "BONE"
    pole.parent_bone = f"hand_{s}"
    bpy.context.view_layer.update()
    pole.matrix_world = m
    bpy.context.view_layer.update()
    o = pole.matrix_world.translation
    ax = (pole.matrix_world.to_3x3() @ mathutils.Vector((0, 0, 1))).normalized()
    v = c - o
    dist = (v - ax * v.dot(ax)).length
    return {"hand": f"hand_{s}", "axis_to_fist_centre_m": round(dist, 4)}


def use_blender_pillow():
    """Make Blender's own Pillow win over a half-deleted one in extensions\\.local (Molecular
    Nodes wheels). No-op outside Blender."""
    if "bpy" not in sys.modules:
        try:
            import bpy  # noqa: F401, PLC0415
        except ImportError:
            return
    import sysconfig  # noqa: PLC0415

    own = Path(sysconfig.get_paths()["purelib"]).resolve()
    if not own.is_dir():
        return
    if str(own) in sys.path:
        sys.path.remove(str(own))
    sys.path.insert(0, str(own))

    def under_own(p):
        try:
            Path(p).resolve().relative_to(own)
            return True
        except (ValueError, OSError):
            return False

    pil = sys.modules.get("PIL")
    if pil is not None and not under_own(getattr(pil, "__file__", None) or "."):
        for k in [k for k in sys.modules if k == "PIL" or k.startswith("PIL.")]:
            del sys.modules[k]
    try:
        import PIL  # noqa: PLC0415
        import PIL.ImageFilter  # noqa: F401, PLC0415
        bad = not under_own(PIL.__file__ or ".")
        err = ""
    except Exception as e:  # noqa: BLE001
        bad, err = True, f" ({type(e).__name__}: {e})"
    if bad:
        raise SystemExit(
            f"Pillow is broken{err}: wanted it under Blender's own site-packages {own}, got "
            f"{getattr(sys.modules.get('PIL'), '__file__', None)}. Uninstall the Molecular Nodes "
            "extension in Blender and delete the folder "
            "%APPDATA%\\Blender Foundation\\Blender\\<ver>\\extensions\\.local\\lib")


def main(argv):
    use_blender_pillow()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/e0")
    ap.add_argument("--res-x", type=int, default=960)
    ap.add_argument("--res-y", type=int, default=720)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--clothes-pack", default="",
                    help="comma-separated .mhclo names from makehuman_system_assets instead "
                         "of the synthetic shirt / trousers")
    a = ap.parse_args(argv)
    from PIL import Image  # noqa: PLC0415
    bpy, _ = bpy_mods()
    out = Path(a.out).resolve()
    (out / "masks").mkdir(parents=True, exist_ok=True)
    scene, cam, chars, prop, floor, world = build(a)
    objs_slots, meta = label_scene(chars, prop)
    pal = dict(zip(sorted(meta), palette(len(meta))))
    (out / "palette.json").write_text(json.dumps({k: list(v) for k, v in pal.items()}, indent=1))
    for c in chars.values():
        pose_arms_down(c["rig"])
    rig2 = chars["char_2"]["rig"]
    for state in ("before", "after"):
        if state == "before":
            for ob in (prop["pole"], prop["cloth"]):
                ob.hide_render = True
            prop["pole"].location = (5, 5, -5)
            held = []
        else:
            pose_raise_left(rig2)
            for ob in (prop["pole"], prop["cloth"]):
                ob.hide_render = False
            grip = place_in_hand(rig2, prop["pole"])
            held = [("char_2.hand_L", "flag_1.handle")]
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        render_rgb(scene, out / f"{state}_rgb.png", a.samples)
        render_id(scene, objs_slots, pal, world, floor, out / f"{state}_id.png")
        live = [(ob, s) for ob, s in objs_slots if not ob.hide_render]
        masks = amodal_masks(live, cam, scene, dg)
        (out / "masks" / state).mkdir(exist_ok=True)
        for k, m in masks.items():
            Image.fromarray(m.astype(np.uint8) * 255).save(out / "masks" / state / f"{k}.png")
        idmap = np.asarray(Image.open(out / f"{state}_id.png").convert("RGB"))
        jts = joints(chars, cam, scene, dg)
        live_meta = {k: v for k, v in meta.items() if k in masks or v["kind"] != "prop"}
        g = graph(live_meta, pal, masks, idmap, jts, held)
        if state == "after":
            g["grip"] = grip
        (out / f"{state}_graph.json").write_text(json.dumps(g, indent=1))
        print(f"{state}: {len(g['parts'])} parts, {len(jts)} joints, {len(g['edges'])} edges")
    print(f"-> {out}; now run: python bench/e0_check.py {out}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
