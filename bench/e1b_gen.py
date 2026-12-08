"""E1b training-pair generator (NEXT_STAGE.md §4; pre-registration in MODERN_BASE_EVAL.md,
"E1b trained"). Builds on bench/e0_render.py (E0 passed 2026-12-02); runs in Blender 5.2 +
MPFB2, or with the `bpy` wheel:

    blender -b -P bench/e1b_gen.py -- --out runs/e1b_data --start 0 --n 200 [--samples 64]
    python bench/e1b_gen.py --summary runs/e1b_data      # CPU: pass rates, contact sheet

One sample = one random scene rendered twice from one camera:
  source  = "before": the target person's arm in some pose, hand open, no object
  target  = "after":  the arm re-posed (or, for no_repose samples, already there), the hand
            closed on an object
  R       = dilate(amodal masks of every part that moved in either state ∪ the object ∪
            cast-shadow changes, d = 1.5% of the image diagonal) — the §3.4 recipe, from the
            renderer instead of hand-drawn layers
  map     = the E1b-zero layout map, same format as at test time (`e1_inpaint.layout_map`):
            source outside R; inside R grey, the object red, the target arm / hand blue.
            None of the map's flat colours appear in the target: copying them is penalised.
  prompt  = a template naming the arm pose and the object (medium "3D render")

Per sample, sample_<n>/: source.png target.png map.png R.png prompt.txt meta.json, and one
line in manifest.jsonl with the checks: ids exact, part-label changes ⊆ R (>= 99%), target
hand and object visible, grip (pole axis within 1.5 cm of the fist centre, or a held object
touching only the target hand). `ok` = all checks; training uses `ok` samples only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# bumped whenever the generated pairs change; a dataset folder holds one version only
GEN_VERSION = "2026-12-03d"   # b: palm grips against the palm, fingers to contact; c: no fingers inside objects;
# d: the curl and the push-out share one 2 mm inside-tolerance
MAP_GREY, MAP_OBJ, MAP_ARM = (128, 128, 128), (220, 30, 30), (40, 80, 230)   # = e1_inpaint
D_FRAC = 0.015                                                                 # = e1_inpaint
COLOURS = {"red": (0.75, 0.08, 0.07), "blue": (0.08, 0.25, 0.75), "green": (0.15, 0.55, 0.25),
           "yellow": (0.85, 0.65, 0.05), "white": (0.85, 0.85, 0.85), "black": (0.05, 0.05, 0.06),
           "grey": (0.35, 0.35, 0.37), "orange": (0.9, 0.35, 0.05), "purple": (0.4, 0.15, 0.55),
           "pink": (0.9, 0.45, 0.6), "brown": (0.35, 0.22, 0.12), "beige": (0.7, 0.6, 0.45)}
# object: (grip, prompt phrase); grip "pole" = along the knuckle line through the fist,
# "wrap" = held against the palm
OBJECTS = {"flag": ("pole", "the pole of a small {c} flag"),
           "umbrella": ("pole", "the handle of an open {c} umbrella"),
           "candle": ("pole", "a tall lit white candle"),
           "microphone": ("pole", "a black handheld microphone"),
           "bottle": ("pole", "a {c} glass bottle"),
           "balloon": ("pole", "the string of a round {c} balloon"),
           "ball": ("wrap", "a {c} ball"),
           "book": ("wrap", "a closed {c} book"),
           "mug": ("wrap", "a {c} mug")}
POSES = {  # upper-arm and forearm world directions for the LEFT arm; x is mirrored for right
    "down": ((0.18, 0.02, -1), (0.08, -0.12, -1)),
    "raise": ((0.8, -0.45, 0.35), (0.25, -0.35, 1.0)),
    "high": ((0.35, -0.25, 1.0), (0.15, -0.2, 1.0)),
    "chest": ((0.25, -0.3, -1), (-0.35, -1, 0.2)),
    "side_low": ((0.3, 0.0, -1), (0.35, -0.6, -0.55)),
    "forward": ((0.2, -1, -0.15), (0.1, -1, 0.25)),
}
POSE_WORDS = {"raise": "raised up to the side", "high": "raised straight up",
              "chest": "bent in front of the chest", "side_low": "lowered at the side, slightly forward",
              "forward": "held out forward", "down": "hanging down"}
TARGET_POSES = ("raise", "high", "chest", "side_low", "forward")
# objects held overhead are only held overhead (a low umbrella / flag / balloon hides the hand
# and is not how people hold them: 3/4 such samples failed `hand_visible` in a test run)
POSES_FOR = {"umbrella": ("raise", "high"), "flag": ("raise", "high"), "balloon": ("raise", "high")}


# ------------------------------------------------------------------ props ---
def make_prop(kind, colour, name):
    """Procedural prop. Returns (root, [(object, part)]) with the grip point at the root's
    origin and the grip axis along the root's local z."""
    import bpy  # noqa: PLC0415
    from e0_render import look  # noqa: PLC0415
    rgb = COLOURS[colour]
    made = []

    def add(op, part, mat, scale=None, **kw):
        getattr(bpy.ops.mesh, op)(**kw)
        ob = bpy.context.active_object
        if scale is not None:            # set after creation (the operator's own scale
            ob.scale = scale             # argument did not size the flag cloth), then baked
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            # into the mesh: closest_point_on_mesh works in local space, and a non-uniform
            # object scale gave wrong distances / normals (a 3 cm book "4 cm deep" in a finger)
        ob.name = f"{name}.{part}"
        ob.data.materials.append(mat)
        made.append((ob, part))
        return ob

    if kind == "flag":
        root = add("primitive_cylinder_add", "handle", look(f"{name}.pole", (0.55, 0.5, 0.45)),
                   radius=0.015, depth=0.8, location=(0, 0, 0.25))
        add("primitive_plane_add", "cloth", look(f"{name}.cloth", rgb), size=1,
            location=(0.17, 0, 0.5), rotation=(math.radians(90), 0, 0), scale=(0.32, 0.2, 1))
    elif kind == "umbrella":
        root = add("primitive_cylinder_add", "handle", look(f"{name}.shaft", (0.15, 0.15, 0.15)),
                   radius=0.012, depth=0.85, location=(0, 0, 0.3))
        add("primitive_cone_add", "canopy", look(f"{name}.canopy", rgb), radius1=0.55,
            radius2=0.02, depth=0.25, location=(0, 0, 0.68))
    elif kind == "candle":
        root = add("primitive_cylinder_add", "body", look(f"{name}.wax", (0.9, 0.88, 0.8)),
                   radius=0.02, depth=0.3, location=(0, 0, 0.05))
        add("primitive_uv_sphere_add", "flame", emission_mat(f"{name}.flame"), radius=0.015,
            location=(0, 0, 0.22), scale=(0.6, 0.6, 1.4))
    elif kind == "microphone":
        root = add("primitive_cylinder_add", "body", look(f"{name}.mic", (0.05, 0.05, 0.05), 0.3),
                   radius=0.018, depth=0.2, location=(0, 0, 0.03))
        add("primitive_uv_sphere_add", "head", look(f"{name}.grille", (0.3, 0.3, 0.32), 0.3),
            radius=0.032, location=(0, 0, 0.15))
    elif kind == "bottle":
        root = add("primitive_cylinder_add", "body", look(f"{name}.glass", rgb, 0.1),
                   radius=0.035, depth=0.22, location=(0, 0, 0.0))
        add("primitive_cylinder_add", "neck", look(f"{name}.neck", rgb, 0.1), radius=0.013,
            depth=0.09, location=(0, 0, 0.15))
    elif kind == "balloon":
        root = add("primitive_cylinder_add", "string", look(f"{name}.string", (0.9, 0.9, 0.9)),
                   radius=0.003, depth=0.6, location=(0, 0, 0.3))
        add("primitive_uv_sphere_add", "balloon", look(f"{name}.rubber", rgb, 0.25), radius=0.15,
            location=(0, 0, 0.72), scale=(1, 1, 1.2))
    elif kind == "ball":
        root = add("primitive_uv_sphere_add", "ball", look(f"{name}.ball", rgb, 0.4),
                   radius=0.11, location=(0, 0, 0))
    elif kind == "book":
        root = add("primitive_cube_add", "book", look(f"{name}.cover", rgb, 0.5), size=1,
                   location=(0, 0, 0), scale=(0.03, 0.16, 0.22))
    elif kind == "mug":
        root = add("primitive_cylinder_add", "body", look(f"{name}.mug", rgb, 0.3),
                   radius=0.045, depth=0.1, location=(0, 0, 0))
        add("primitive_torus_add", "handle", look(f"{name}.mug2", rgb, 0.3),
            major_radius=0.03, minor_radius=0.007, location=(0.05, 0, 0),
            rotation=(math.radians(90), 0, 0))
    else:
        raise ValueError(kind)
    bpy.context.view_layer.update()
    pivot = bpy.data.objects.new(f"{name}.root", None)
    bpy.context.scene.collection.objects.link(pivot)
    for ob, _ in made:
        m = ob.matrix_world.copy()
        ob.parent = pivot
        ob.matrix_world = m
    return pivot, made


def emission_mat(name):
    from e0_render import emission  # noqa: PLC0415
    m = emission(name, (255, 200, 80))
    m.node_tree.nodes["Emission"].inputs["Strength"].default_value = 6.0
    return m


def palm_normal(rig, s):
    """Unit vector from the knuckles into the palm (where the curled fingers point)."""
    from e0_render import bone_head, bone_tail  # noqa: PLC0415
    _, d = fist_axis_safe(rig, s)
    h = (bone_tail(rig, f"hand_{s}") - bone_head(rig, f"hand_{s}")).normalized()
    h = (h - d * h.dot(d)).normalized()
    v = bone_tail(rig, f"middle_03_{s}") - bone_head(rig, f"middle_01_{s}")
    v = v - d * v.dot(d) - h * v.dot(h)     # neither along the knuckles nor along the hand
    return v.normalized()


def fist_axis_safe(rig, s):
    from e0_render import fist_axis  # noqa: PLC0415
    return fist_axis(rig, s)


def place_prop(rig, root, s, grip, size, main=None, kind=""):
    """Pole grip: the root's z axis along the knuckle line through the fist centre (the E0
    placement); returns the axis-to-fist-centre distance (m).
    Wrap grip (ball, book, mug): the object against the palm — centred `size` m out along the
    palm normal from the palm centre, a book's flat side and a mug's axis turned to the hand —
    then each finger is closed until its tip reaches the object's surface; returns None (the
    grip is checked by `fingertip_contacts`). Placing the object near the fist with a fixed
    curl left a book floating beside the fingers (v2 gate, sample 31)."""
    import bpy  # noqa: PLC0415
    import mathutils  # noqa: PLC0415
    from e0_render import bone_head, bone_tail, curl_fingers, roll_hand_upright  # noqa: PLC0415
    bpy.context.view_layer.update()
    if grip == "pole":
        curl_fingers(rig, s, 70)                 # fist axis is defined on a closed hand
        roll_hand_upright(rig, s)
        c, d = fist_axis_safe(rig, s)
        n = palm_normal(rig, s)
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = mathutils.Vector((0, 0, 1)).rotation_difference(d)
        root.location = c
        curl_fingers(rig, s, 0)                  # then re-close onto the pole (close_on)
    else:
        curl_fingers(rig, s, 60)             # the palm normal is read from the curl direction,
        n = palm_normal(rig, s)              # so the fingers must be bent when it is taken
        curl_fingers(rig, s, 0)
        hand_dir = (bone_tail(rig, f"hand_{s}") - bone_head(rig, f"hand_{s}")).normalized()
        knuckles = (bone_head(rig, f"pinky_01_{s}") - bone_head(rig, f"index_01_{s}")).normalized()
        palm = bone_head(rig, f"hand_{s}") * 0.35 + bone_tail(rig, f"hand_{s}") * 0.65
        if kind == "book":       # local x (thin) -> palm normal, local z (long) -> hand direction
            z = (hand_dir - n * hand_dir.dot(n)).normalized()     # orthonormal frame
            M = mathutils.Matrix((n, z.cross(n), z)).transposed()
            q = M.to_quaternion()
        elif kind == "mug":      # mug axis along the knuckle line, as a cup is held
            q = mathutils.Vector((0, 0, 1)).rotation_difference(knuckles)
        else:
            q = mathutils.Quaternion()
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
        root.location = palm + n * size
    bpy.context.view_layer.update()
    m = root.matrix_world.copy()
    root.parent = rig
    root.parent_type = "BONE"
    root.parent_bone = f"hand_{s}"
    bpy.context.view_layer.update()
    root.matrix_world = m
    bpy.context.view_layer.update()
    # push the object out along the palm normal until no point of the open hand is inside it
    # (a book's or a bottle's surface otherwise started inside the fingers and the palm)
    for _ in range(40):
        if penetration(rig, s, main) <= PEN_TOL:
            break
        root.matrix_world = mathutils.Matrix.Translation(n * 0.003) @ root.matrix_world
        bpy.context.view_layer.update()
    close_on(rig, s, main)
    if grip != "pole":
        return None
    o = root.matrix_world.translation
    ax = (root.matrix_world.to_3x3() @ mathutils.Vector((0, 0, 1))).normalized()
    v = c - o
    return round((v - ax * v.dot(ax)).length, 4)


FINGERS = ("index", "middle", "ring", "pinky")
# one tolerance for "inside": the push-out stops at <= 2 mm, so the curl must accept 2 mm too;
# with zero tolerance a finger starting 1 mm inside never bent (V-sign candle grips, v2c gate)
PEN_TOL = 0.002


def surface_distance(obj, p):
    """World distance from point p to the evaluated surface of obj."""
    return signed_distance(obj, p)[0]


def signed_distance(obj, p):
    """(unsigned distance, inside?) from point p to obj's closed surface; inside when p lies
    behind the surface normal at the closest point."""
    import bpy  # noqa: PLC0415
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    inv = ev.matrix_world.inverted()
    ok, loc, nrm, _ = ev.closest_point_on_mesh(inv @ p)
    if not ok:
        return float("inf"), False
    w = ev.matrix_world @ loc
    n = (ev.matrix_world.to_3x3().inverted().transposed() @ nrm).normalized()
    return (w - p).length, (p - w).dot(n) < 0


def finger_points(rig, s, f):
    """Points along one finger: each segment's head and the tip."""
    from e0_render import bone_head, bone_tail  # noqa: PLC0415
    segs = ("02", "03") if f == "thumb" else ("01", "02", "03")
    pts = [bone_head(rig, f"{f}_{n}_{s}") for n in segs if f"{f}_{n}_{s}" in rig.pose.bones]
    pts += [(bone_head(rig, f"{f}_{n}_{s}") + bone_tail(rig, f"{f}_{n}_{s}")) / 2
            for n in segs if f"{f}_{n}_{s}" in rig.pose.bones]
    return pts + [bone_tail(rig, f"{f}_03_{s}")]


def penetration(rig, s, obj):
    """Deepest finger point inside the object (m); 0 when none is inside."""
    deep = 0.0
    for f in FINGERS + ("thumb",):
        for p in finger_points(rig, s, f):
            d, inside = signed_distance(obj, p)
            if inside:
                deep = max(deep, d)
    return deep


def close_on(rig, s, obj, tol=0.012, max_deg=95, step=5):
    """Curl each finger (all three joints together) in steps until its tip is within `tol`
    of the object's surface, stopping one step early if any point of the finger would go inside
    the object (fingers cut into books when only the tip was watched); thumb likewise, half
    the angle."""
    import bpy  # noqa: PLC0415
    import mathutils  # noqa: PLC0415
    from e0_render import bone_tail  # noqa: PLC0415
    for f in FINGERS + ("thumb",):
        segs = ("02", "03") if f == "thumb" else ("01", "02", "03")
        def set_deg(deg):
            for n in segs:
                pb = rig.pose.bones.get(f"{f}_{n}_{s}")
                if pb is not None:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = mathutils.Euler((math.radians(deg / (2 if f == "thumb" else 1)), 0, 0))
            bpy.context.view_layer.update()
        last = 0
        for deg in range(0, max_deg + 1, step):
            set_deg(deg)
            if any(inside and d > PEN_TOL for d, inside in
                   (signed_distance(obj, p) for p in finger_points(rig, s, f))):
                set_deg(last)
                break
            last = deg
            if surface_distance(obj, bone_tail(rig, f"{f}_03_{s}")) <= tol:
                break


def fingertip_contacts(rig, s, obj, tol=0.02):
    """How many of the four fingertips lie within `tol` m of the object's surface."""
    from e0_render import bone_tail  # noqa: PLC0415
    return sum(surface_distance(obj, bone_tail(rig, f"{f}_03_{s}")) <= tol for f in FINGERS)


# ------------------------------------------------------------------ scene ---
def pose_arm(rig, s, pose, rng, jitter=0.12):
    from e0_render import aim_bone  # noqa: PLC0415
    up, fo = POSES[pose]
    sx = 1 if s == "l" else -1
    j = lambda v: tuple(c + rng.uniform(-jitter, jitter) for c in (v[0] * sx, v[1], v[2]))  # noqa: E731
    aim_bone(rig, f"upperarm_{s}", j(up))
    aim_bone(rig, f"lowerarm_{s}", j(fo))


def pose_arm_body(rig, s, up, fo):
    """E4j: aim the upper arm / forearm along directions given in the person's BODY frame
    (x = their left, y = their forward, z = up). `pose_arm` above uses world directions and
    ignores the rig's yaw; E1b data keeps that behaviour."""
    from e0_render import aim_bone  # noqa: PLC0415
    aim_bone(rig, f"upperarm_{s}", body_to_world_dir(rig, up))
    aim_bone(rig, f"lowerarm_{s}", body_to_world_dir(rig, fo))


def rig_yaw(rig):
    return float(rig.rotation_euler[2])


def body_to_world_dir(rig, d):
    """Body frame -> world direction. MPFB humans face -y at yaw 0 with their left at +x."""
    c, s_ = math.cos(rig_yaw(rig)), math.sin(rig_yaw(rig))
    lx, ly, lz = d[0], -d[1], d[2]                       # body (left, fwd, up) -> rig local
    return (c * lx - s_ * ly, s_ * lx + c * ly, lz)


# joint name -> (bone, head|tail); L/R from the person's own side
DUMP_JOINTS = {"shoulder": ("upperarm_{s}", "head"), "elbow": ("lowerarm_{s}", "head"),
               "wrist": ("hand_{s}", "head"), "hand_end": ("hand_{s}", "tail"),
               "hip": ("thigh_{s}", "head"), "knee": ("calf_{s}", "head"),
               "ankle": ("foot_{s}", "head")}
DUMP_CENTRE = {"pelvis": ("pelvis", "head"), "neck": ("neck_01", "head"),
               "head": ("head", "head"), "head_top": ("head", "tail")}


def joint_dump(chars, cam, scene):
    """E4j joint dump (NEXT_STAGE §8): per person, world 3D joints (shoulder / elbow / wrist /
    hand end, hips, knees, ankles, pelvis, neck, head), their 2D projections in the render,
    bone lengths of both arms, and the rig's origin and yaw (to build the body frame); plus the
    camera. Read from the posed rig, so call it after posing and before rendering."""
    import bpy  # noqa: PLC0415
    from e0_render import bone_head, bone_tail, project  # noqa: PLC0415
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    for inst, c in chars.items():
        rig = c["rig"]
        j = {}
        for name, (bone, end) in DUMP_JOINTS.items():
            for s in "lr":
                b = bone.format(s=s)
                if b in rig.pose.bones:
                    p = bone_head(rig, b) if end == "head" else bone_tail(rig, b)
                    j[f"{name}_{s.upper()}"] = [float(v) for v in p]
        for name, (b, end) in DUMP_CENTRE.items():
            if b in rig.pose.bones:
                p = bone_head(rig, b) if end == "head" else bone_tail(rig, b)
                j[name] = [float(v) for v in p]
        names = sorted(j)
        px, z = project(cam, scene, dg, np.array([j[k] for k in names]))
        L = lambda a, b: float(np.linalg.norm(np.subtract(j[a], j[b])))  # noqa: E731
        out[inst] = {"origin": [float(v) for v in rig.location], "yaw": rig_yaw(rig),
                     "joints": j,
                     "joints_2d": {k: [round(float(px[i, 0]), 1), round(float(px[i, 1]), 1)]
                                   for i, k in enumerate(names)},
                     "in_front_of_camera": {k: bool(z[i] > 0) for i, k in enumerate(names)},
                     "bone_lengths": {f"upper_arm_{S}": L(f"shoulder_{S}", f"elbow_{S}")
                                      for S in "LR"} |
                                     {f"forearm_{S}": L(f"elbow_{S}", f"wrist_{S}") for S in "LR"}}
    W, H = scene.render.resolution_x, scene.render.resolution_y
    cam_rec = {"location": [float(v) for v in cam.matrix_world.translation],
               "matrix_world": [[float(v) for v in row] for row in cam.matrix_world],
               "lens_mm": float(cam.data.lens), "sensor_mm": float(cam.data.sensor_width),
               "res": [W, H]}
    return {"persons": out, "camera": cam_rec}


def build_scene(rng, args, mp):
    import bpy  # noqa: PLC0415
    from e0_render import cloth_from_body, look  # noqa: PLC0415
    bpy.ops.wm.read_factory_settings(use_empty=True)
    from e0_render import enable_mpfb  # noqa: PLC0415
    mp = enable_mpfb()
    HS = mp["HumanService"]
    scene = bpy.context.scene
    n = rng.randint(2, 4)
    spacing = rng.uniform(0.55, 0.85)
    chars = {}
    for k in range(n):
        inst = f"char_{k + 1}"
        body = HS.create_human()
        try:
            for key, lo, hi in (("gender", 0, 1), ("age", 0.3, 0.9), ("muscle", 0.3, 0.7),
                                ("weight", 0.3, 0.7), ("height", 0.3, 0.8)):
                mp["Props"].set_value(key, rng.uniform(lo, hi), entity_reference=body)
            mp["TargetService"].reapply_macro_details(body)
        except Exception as e:  # noqa: BLE001
            print(f"  {inst}: macro change skipped ({e})")
        rig = HS.add_builtin_rig(body, "game_engine")
        rig.name, body.name = f"{inst}.rig", f"{inst}.body"
        rig.location = ((k - (n - 1) / 2) * spacing + rng.uniform(-0.1, 0.1),
                        rng.uniform(-0.35, 0.35), 0)
        rig.rotation_euler = (0, 0, math.radians(rng.uniform(-30, 30)))
        if args.assets == "pack":
            chars[inst] = dress_from_pack(body, rig, inst, rng, mp)
            continue
        tone = rng.uniform(0.25, 0.85)
        skin = look(f"{inst}.skin", (0.35 + 0.5 * tone, 0.22 + 0.4 * tone, 0.15 + 0.35 * tone), 0.5)
        shirt_c, trou_c = rng.sample(sorted(COLOURS), 2)
        sleeve = rng.choice(("long", "long", "short"))
        keep = {"torso", "upper_arm", "forearm"} if sleeve == "long" else {"torso", "upper_arm"}
        shirt = cloth_from_body(body, rig, f"{inst}.shirt", keep, 0.008,
                                look(f"{inst}.shirt_mat", COLOURS[shirt_c], 0.8))
        trousers = cloth_from_body(body, rig, f"{inst}.trousers", {"thigh", "shin"}, 0.009,
                                   look(f"{inst}.trousers_mat", COLOURS[trou_c], 0.8))
        chars[inst] = {"rig": rig, "body": body, "skin": skin, "cloth": [shirt, trousers],
                       "shirt": shirt_c, "sleeve": sleeve}
    # camera
    W, H = (args.res, int(args.res * 0.75)) if rng.random() < 0.6 else (int(args.res * 0.75), args.res)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = rng.uniform(32, 60)
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    yaw = math.radians(rng.uniform(-35, 35))
    dist = rng.uniform(2.6, 4.2) * (1 + 0.15 * (n - 2))
    height = rng.uniform(0.9, 2.0)
    cam.location = (dist * math.sin(yaw), -dist * math.cos(yaw), height)
    tgt = rng.choice(sorted(chars))                     # camera aims at the target person
    tl = chars[tgt]["rig"].location
    target = __import__("mathutils").Vector((tl.x + rng.uniform(-0.3, 0.3), tl.y,
                                             rng.uniform(1.0, 1.4)))
    cam.location = (cam.location[0] + tl.x, cam.location[1] + tl.y, cam.location[2])
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    sun_d = bpy.data.lights.new("sun", "SUN")
    sun_d.energy = rng.uniform(1.5, 4.5)
    sun = bpy.data.objects.new("sun", sun_d)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(rng.uniform(20, 65)), 0, math.radians(rng.uniform(0, 360)))
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        *[rng.uniform(0.3, 0.8) for _ in range(3)], 1)
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor.data.materials.append(look("floor_mat", tuple(rng.uniform(0.2, 0.6) for _ in range(3)), 0.9))
    hdri = None
    if args.hdri_dir:
        hdri = hdri_world(world, args.hdri_dir, rng)
        floor.is_shadow_catcher = True       # HDRI ground shows through, people still cast shadows
        sun_d.energy *= 0.5
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.engine = "CYCLES"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene["e1b_hdri"] = hdri or ""
    return scene, cam, chars, floor, world, tgt


def hdri_world(world, hdri_dir, rng):
    """Environment texture from a random .exr / .hdr in hdri_dir, random yaw and strength.
    render_id still blacks it out (it sets the Background node's strength to 0)."""
    import bpy  # noqa: PLC0415
    files = sorted(p for p in Path(hdri_dir).iterdir() if p.suffix.lower() in (".exr", ".hdr"))
    if not files:
        raise SystemExit(f"no .exr / .hdr in {hdri_dir}")
    f = rng.choice(files)
    nt = world.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(f), check_existing=True)
    mapping = nt.nodes.new("ShaderNodeMapping")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping.inputs["Rotation"].default_value = (0, 0, math.radians(rng.uniform(0, 360)))
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    bg = nt.nodes["Background"]
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = rng.uniform(0.7, 1.4)
    return f.name


TOPS = ("shirt", "tshirt", "t-shirt", "sweater", "hoodie", "jacket", "top", "blouse", "tank")
BOTTOMS = ("pants", "jeans", "trousers", "shorts", "skirt")
FULL = ("dress", "suit", "jumpsuit", "overall")
SHOES = ("shoes", "shoe", "boots", "sneaker")
NONREAL_SKINS = ("toon",)          # toon01.mhmat gave a white mask-like face (v2 gate, sample 40)


def wrap_grip_ok(touches, tgt, side):
    """A palm-held object touches the target's own hand and no other person's hand. Only
    BODY hand parts count (`inst.hand_X`); clothing parts over the hand (`inst.outfit.hand_X`,
    a sleeve cuff) are the same hand — counting them failed 4 good samples in the v2 gate."""
    body_hands = sorted({k for k in touches if k.count(".") == 1})
    return body_hands == [f"{tgt}.hand_{side}"]


def realistic_skins(pack_assets):
    return not any(any(x in (c.get("skin") or "").lower() for x in NONREAL_SKINS)
                   for c in (pack_assets or {}).values())


def choose_clothes(names, rng):
    """Pure choice over clothes asset names -> [(slot, name)]. A full outfit (25% when a
    top + bottom pair also exists, always when it does not), else top + bottom; shoes
    are always added when any exist. SystemExit if neither option is available."""
    def match(words):
        return sorted(k for k in names if any(w in k.lower() for w in words))
    tops, bottoms, fulls, shoes = match(TOPS), match(BOTTOMS), match(FULL), match(SHOES)
    pair = bool(tops and bottoms)
    roll_full = rng.random() < 0.25
    if fulls and (roll_full or not pair):
        chosen = [("outfit", rng.choice(fulls))]
    elif pair:
        chosen = [("top", rng.choice(tops)), ("bottom", rng.choice(bottoms))]
    else:
        raise SystemExit("makehuman_system_assets: no full outfit and no top + bottom pair "
                         "matching the FULL / TOPS / BOTTOMS keywords — install the pack, "
                         "or extend the keyword lists")
    if shoes:
        chosen.append(("shoes", rng.choice(shoes)))
    return chosen


def dress_from_pack(body, rig, inst, rng, mp):
    """v2: MPFB makehuman_system_assets — a random skin, eyes / brows / lashes, hair, and
    clothes (one full-body item, or a top + a bottom, plus shoes), each fitted and rigged by MPFB.
    Clothes are chosen by keywords in their asset labels; no match -> SystemExit (a dataset
    must not silently mix asset versions)."""
    HS, AS = mp["HumanService"], mp["AssetService"]

    def pick(subdir, kind, words=None, exclude=()):
        AS.update_asset_list(asset_subdir=subdir, asset_type=kind)
        items = AS.get_asset_list(asset_subdir=subdir, asset_type=kind)
        names = sorted(k for k in items if (words is None or any(w in k.lower() for w in words))
                       and not any(x in k.lower() for x in exclude))
        return items[rng.choice(names)]["full_path"] if names else None

    skin = pick("skins", "mhmat", exclude=NONREAL_SKINS)
    if skin:
        HS.set_character_skin(skin, body)
    for subdir, atype in (("eyes", "Eyes"), ("eyebrows", "Eyebrows"), ("eyelashes", "Eyelashes")):
        p = pick(subdir, "mhclo")
        if p:
            HS.add_mhclo_asset(p, body, asset_type=atype)
    hair = pick("hair", "mhclo") if rng.random() < 0.85 else None
    if hair:
        HS.add_mhclo_asset(hair, body, asset_type="Hair")
    AS.update_asset_list(asset_subdir="clothes", asset_type="mhclo")
    items = AS.get_asset_list(asset_subdir="clothes", asset_type="mhclo")
    chosen = [(slot, items[k]["full_path"]) for slot, k in choose_clothes(sorted(items), rng)]
    before = {o.name for o in rig.children_recursive}
    for slot, path in chosen:
        HS.add_mhclo_asset(path, body, asset_type="Clothes")
        new = [o for o in rig.children_recursive if o.name not in before and o.type == "MESH"]
        for o in new:
            o.name = f"{inst}.{slot}"
        before |= {o.name for o in rig.children_recursive}
    extras = [o for o in rig.children_recursive if o.type == "MESH" and o is not body]
    for o in extras:                         # hair / eyes / brows / lashes / clothes
        if not o.name.startswith(f"{inst}."):
            o.name = f"{inst}.{o.name.split('.')[0].lower().replace(' ', '_')}"
    return {"rig": rig, "body": body, "skin": body.data.materials[0], "cloth": extras,
            "shirt": "", "sleeve": "pack",
            "assets": {"skin": Path(skin).name if skin else None,
                       "hair": Path(hair).name if hair else None,
                       "clothes": {slot: Path(p).name for slot, p in chosen}}}


def label(chars, prop_parts, obj_inst):
    from e0_render import assign_part_slots, face_parts  # noqa: PLC0415
    objs_slots, meta = [], {}
    for inst, c in chars.items():
        rig = c["rig"]
        for ob, kind in [(c["body"], "body")] + [(o, "cloth") for o in c["cloth"]]:
            mat = c["skin"] if kind == "body" else ob.data.materials[0]
            fp = face_parts(ob, rig)
            if kind == "cloth":
                g = ob.name.split(".")[-1]
                fp = [(f"{g}.{p[0]}", p[1]) if p else None for p in fp]
            slots = assign_part_slots(ob, fp, inst, mat)
            objs_slots.append((ob, slots))
            for key in slots.values():
                tail = key.split(".", 1)[1]
                garment, part = tail.split(".", 1) if kind == "cloth" else (None, tail)
                base, side = part.rsplit("_", 1) if part.endswith(("_L", "_R")) else (part, "")
                meta[key] = {"instance": inst, "kind": kind, "garment": garment,
                             "part": base, "side": side}
    for ob, part in prop_parts:
        key = f"{obj_inst}.{part}"
        objs_slots.append((ob, {0: key}))
        meta[key] = {"instance": obj_inst, "kind": "prop", "garment": None, "part": part, "side": ""}
    return objs_slots, meta


# ------------------------------------------------------------------ one sample ---
def disk_dilate(m, d):
    from e1_inpaint import disk_dilate as dd  # noqa: PLC0415
    return dd(m, d)


def decode(idmap, pal, tol=3):
    keys = list(pal)
    cols = np.array([pal[k] for k in keys])
    dd = np.abs(idmap[:, :, None, :].astype(int) - cols[None, None]).max(-1)
    lab = np.where(dd.min(-1) <= tol, dd.argmin(-1), -1)
    lab[idmap.max(-1) <= tol] = -2
    return keys, lab


def one_sample(n, args, mp):
    import bpy  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from e0_render import (amodal_masks, curl_fingers, palette, render_id,  # noqa: PLC0415
                           render_rgb)
    rng = random.Random(args.seed * 1_000_003 + n)
    scene, cam, chars, floor, world, tgt = build_scene(rng, args, mp)
    from e0_render import bone_head  # noqa: PLC0415
    near = min("lr", key=lambda x: (bone_head(chars[tgt]["rig"], f"hand_{x}")
                                    - cam.location).length)
    s = near if rng.random() < 0.8 else ("r" if near == "l" else "l")   # mostly the camera-side arm
    side = "L" if s == "l" else "R"
    obj_kind = args.only_object or rng.choice(sorted(OBJECTS))
    grip, phrase = OBJECTS[obj_kind]
    obj_col = rng.choice(sorted(COLOURS))
    root, parts = make_prop(obj_kind, obj_col, "obj_1")
    pose_after = rng.choice(POSES_FOR.get(obj_kind, TARGET_POSES))
    repose = rng.random() >= args.p_no_repose
    pose_before = rng.choice(("down", "down", "side_low", "chest")) if repose else pose_after
    if repose and pose_before == pose_after:
        pose_before = "down"
    for inst, c in chars.items():                       # everyone's arms; target arm later
        for ss in "lr":
            if inst == tgt and ss == s:
                continue
            pose_arm(c["rig"], ss, rng.choice(("down", "down", "down", "chest", "side_low")), rng)
    rig = chars[tgt]["rig"]
    objs_slots, meta = label(chars, parts, "obj_1")
    pal = dict(zip(sorted(meta), palette(len(meta))))
    out = Path(args.out) / f"sample_{n:05d}"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"n": n, "id": out.name, "gen_version": GEN_VERSION, "asset_version": asset_version(args),
           "hdri": scene["e1b_hdri"],
           "pack_assets": {k: c.get("assets") for k, c in chars.items() if c.get("assets")},
           "target": tgt, "arm": side, "object": obj_kind,
           "colour": obj_col, "grip": grip, "pose_before": pose_before, "pose_after": pose_after,
           "repose": repose, "n_people": len(chars), "res": [scene.render.resolution_x,
                                                             scene.render.resolution_y]}
    states = {}
    for state in ("before", "after"):
        if state == "before":
            pose_arm(rig, s, pose_before, rng, jitter=0.0)
            for ob, _ in parts:
                ob.hide_render = True
            root.location = (50, 50, -50)
        else:
            if repose:
                pose_arm(rig, s, pose_after, rng, jitter=0.1)
            for ob, _ in parts:
                ob.hide_render = False
            main = parts[0][0]
            rec["grip_axis_m"] = place_prop(rig, root, s, grip,
                                            {"ball": 0.115, "book": 0.02, "mug": 0.05}.get(obj_kind, 0),
                                            main=main, kind=obj_kind)
            bpy.context.view_layer.update()
            # a balloon string (3 mm) is thinner than a closed fist's hole: tips stop ~2-3 cm away
            rec["fingertip_contacts"] = fingertip_contacts(rig, s, main,
                                                           tol=0.035 if obj_kind == "balloon" else 0.02)
            rec["finger_penetration_m"] = round(penetration(rig, s, main), 4)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        render_rgb(scene, out / f"{state}_rgb.png", args.samples)
        render_id(scene, objs_slots, pal, world, floor, out / f"{state}_id.png")
        live = [(ob, sl) for ob, sl in objs_slots if not ob.hide_render]
        states[state] = {"masks": amodal_masks(live, cam, scene, dg),
                         "id": np.asarray(Image.open(out / f"{state}_id.png").convert("RGB")),
                         "rgb": np.asarray(Image.open(out / f"{state}_rgb.png").convert("RGB"))}
    return finish(out, rec, states, pal, tgt, side, obj_kind, obj_col, phrase, chars)


def shading_change(x, y, radius=3, thr=18):
    """Cast-shadow changes: mean-luminance difference after a Gaussian blur, so render noise
    (8-sample test renders speckled R with grey blobs) does not count; blobs < 0.02% of the
    image are dropped."""
    from PIL import Image, ImageFilter  # noqa: PLC0415
    lum = lambda im: np.asarray(Image.fromarray(im).convert("L").filter(  # noqa: E731
        ImageFilter.GaussianBlur(radius)), np.float32)
    m = np.abs(lum(x) - lum(y)) > thr
    if m.sum() < 2e-4 * m.size:
        return np.zeros_like(m)
    return m


def finish(out, rec, states, pal, tgt, side, obj_kind, obj_col, phrase, chars):
    """R, map, prompt, checks; writes the sample files."""
    from PIL import Image  # noqa: PLC0415
    b, a = states["before"], states["after"]
    H, W = b["rgb"].shape[:2]
    d = int(round(D_FRAC * math.hypot(W, H)))
    _, lb = decode(b["id"], pal)
    _, la = decode(a["id"], pal)
    geom = lb != la
    # §3.4 recipe: old ∪ new amodal masks of the target arm (body + sleeve parts), the object,
    # every pixel whose part label changed (shoulder / torso deformation), cast shadows; then
    # dilate (covers the joint discs). Whole-part masks of torso / legs are NOT included:
    # re-posing an arm moves them by a few pixels, which would make R the whole person.
    arm_parts = (f"hand_{side}", f"forearm_{side}", f"upper_arm_{side}")
    moved = geom.copy()
    for st in (b, a):
        for k, m in st["masks"].items():
            if (k.startswith(f"{tgt}.") and k.split(".")[-1] in arm_parts) or k.startswith("obj_1."):
                moved |= m
    R0 = disk_dilate(moved, d)
    shade = (shading_change(b["rgb"], a["rgb"]) & ~geom & ~R0)
    R = disk_dilate(moved | shade, d)
    arm_keys = [k for k in a["masks"] if k.startswith(f"{tgt}.") and k.split(".")[-1] in
                (f"hand_{side}", f"forearm_{side}", f"upper_arm_{side}")]
    obj_keys = [k for k in a["masks"] if k.startswith("obj_1.")]
    arm = np.zeros((H, W), bool)
    for k in arm_keys:
        arm |= a["masks"][k]
    obj = np.zeros((H, W), bool)
    for k in obj_keys:
        obj |= a["masks"][k]
    mp = b["rgb"].copy()
    mp[R] = MAP_GREY
    mp[obj & R] = MAP_OBJ
    mp[arm & R] = MAP_ARM
    keys = list(pal)
    vis = lambda lab, key: int((lab == keys.index(key)).sum()) if key in keys else 0  # noqa: E731
    hand_vis = vis(la, f"{tgt}.hand_{side}")
    hand_amodal = int(a["masks"].get(f"{tgt}.hand_{side}", np.zeros(1, bool)).sum())
    obj_vis = sum(vis(la, k) for k in obj_keys)
    unknown = max(((lb == -1).sum() / max(1, (lb != -2).sum())),
                  ((la == -1).sum() / max(1, (la != -2).sum())))
    in_R = (geom & R).sum() / max(1, geom.sum())
    # every grip, pole or palm: the object touches only the target's own hand (2D), >= 3 of 4
    # fingertips lie on its surface and no finger is > 5 mm inside it (3D)
    hands = [k for k in a["masks"] if k.split(".")[-1] in ("hand_L", "hand_R")]
    touch = sorted(k for k in hands if (disk_dilate(obj, 3) & a["masks"][k]).any())
    grip_ok = wrap_grip_ok(touch, tgt, side) and rec.get("fingertip_contacts", 0) >= 3
    rec["touches"] = touch
    # no finger more than 5 mm inside the held object (3D; pole grips included)
    grip_ok = grip_ok and rec.get("finger_penetration_m", 0.0) <= 0.005
    checks = {"ids_exact": bool(unknown <= 0.001), "geom_in_R": bool(in_R >= 0.99),
              # the hand may be largely covered by what it holds (a ball, a bottle): require it
              # big enough in frame (amodal) and not hidden (>= 10 px seen); scaled with size
              "hand_visible": bool(hand_amodal >= 1.5e-4 * H * W and hand_vis >= 10),
              "object_visible": bool(obj_vis >= 4e-4 * H * W),
              "grip": bool(grip_ok), "R_nonempty": bool(R.any()),
              "realistic_skins": realistic_skins(rec.get("pack_assets")),
              "map_colours_absent_from_target": bool(not any(
                  (np.abs(a["rgb"].astype(int) - np.array(c)).max(-1) <= 2).mean() > 0.002
                  for c in (MAP_OBJ, MAP_ARM)))}
    sleeve = chars[tgt]["sleeve"]
    arm_word = "left" if side == "L" else "right"
    garment = ("" if sleeve == "pack" else f", {chars[tgt]['shirt']} " +
               ("sleeve" if sleeve == "long" else "short sleeve and bare forearm"))
    prompt = (f"the person's {arm_word} arm {POSE_WORDS[rec['pose_after']]}, the hand gripping "
              f"{phrase.format(c=obj_col)}{garment}, 3D render")
    Image.fromarray(b["rgb"]).save(out / "source.png")
    Image.fromarray(a["rgb"]).save(out / "target.png")
    Image.fromarray(mp).save(out / "map.png")
    Image.fromarray(R.astype(np.uint8) * 255).save(out / "R.png")
    (out / "prompt.txt").write_text(prompt + "\n")
    for f in ("before_rgb.png", "after_rgb.png"):
        (out / f).unlink(missing_ok=True)
    rec.update(prompt=prompt, checks=checks, ok=all(checks.values()),
               R_frac=round(float(R.mean()), 4), geom_in_R=round(float(in_R), 4),
               shadow_px=int(shade.sum()), hand_visible_px=hand_vis, hand_amodal_px=hand_amodal,
               object_visible_px=obj_vis)
    (out / "meta.json").write_text(json.dumps(rec, indent=1))
    return rec


# ------------------------------------------------------------------ summary (CPU) ---
def summary(d: Path):
    from collections import Counter  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    recs = [json.loads(l) for l in (d / "manifest.jsonl").read_text().splitlines() if l.strip()]
    ok = [r for r in recs if r["ok"]]
    print(f"{len(ok)}/{len(recs)} samples pass all checks")
    for c in recs[0]["checks"]:
        print(f"  {c:<32} fail {sum(not r['checks'][c] for r in recs)}")
    print("  objects:", dict(Counter(r["object"] for r in ok)))
    print("  poses:", dict(Counter(r["pose_after"] for r in ok)), " repose:",
          dict(Counter(r["repose"] for r in ok)))
    pick = random.Random(0).sample(ok, min(8, len(ok)))
    tiles = []
    for r in pick:
        s = d / r["id"]
        ims = [Image.open(s / f).convert("RGB") for f in ("source.png", "map.png", "target.png")]
        h = 220
        ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
        row = Image.new("RGB", (sum(i.width for i in ims) + 12, h + 16), "white")
        ImageDraw.Draw(row).text((2, 2), f"{r['id']} {r['object']} {r['pose_before']}->{r['pose_after']}",
                                 fill=(0, 0, 0))
        x = 0
        for im in ims:
            row.paste(im, (x, 16))
            x += im.width + 6
        tiles.append(row)
    if tiles:
        Wd = max(t.width for t in tiles)
        sheet = Image.new("RGB", (Wd * 2, sum(t.height for t in tiles[::2])), "white")
        y = 0
        for i in range(0, len(tiles), 2):
            sheet.paste(tiles[i], (0, y))
            if i + 1 < len(tiles):
                sheet.paste(tiles[i + 1], (Wd, y))
            y += tiles[i].height
        sheet.save(d / "sheet.png")
        print(f"contact sheet -> {d / 'sheet.png'} (source | map | target)")


def asset_version(args):
    return {("synthetic", False): "v1", ("synthetic", True): "v1+hdri",
            ("pack", False): "v2-nohdri", ("pack", True): "v2"}[(args.assets, bool(args.hdri_dir))]


def recheck(d: Path):
    """Re-apply the fixed `grip` (wrap) and the new `realistic_skins` checks to samples already
    generated, from their stored `touches` / `pack_assets`; rewrites manifest.jsonl (old copy
    kept as manifest.before_recheck.jsonl) and each meta.json. No re-rendering."""
    man = d / "manifest.jsonl"
    recs = [json.loads(l) for l in man.read_text().splitlines() if l.strip()]
    (d / "manifest.before_recheck.jsonl").write_text(man.read_text())
    changed = 0
    for r in recs:
        if not r.get("checks"):
            continue
        old = r["ok"]
        if r.get("grip") == "wrap" and "touches" in r:
            r["checks"]["grip"] = wrap_grip_ok(r["touches"], r["target"], r["arm"])
        r["checks"]["realistic_skins"] = realistic_skins(r.get("pack_assets"))
        r["ok"] = all(r["checks"].values())
        changed += old != r["ok"]
        mp = d / r["id"] / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            m.update(checks=r["checks"], ok=r["ok"])
            mp.write_text(json.dumps(m, indent=1))
    man.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"rechecked {len(recs)} samples; ok changed for {changed}; "
          f"{sum(r['ok'] for r in recs)}/{len(recs)} pass")


def self_test():
    assert wrap_grip_ok(["char_3.hand_R", "char_3.outfit.hand_R"], "char_3", "R")
    assert not wrap_grip_ok(["char_2.hand_L", "char_3.hand_R", "char_3.outfit.hand_R"], "char_2", "L")
    assert not wrap_grip_ok([], "char_1", "L")
    assert not realistic_skins({"char_1": {"skin": "toon01.mhmat"}})
    assert realistic_skins({"char_1": {"skin": "old_asian_female.mhmat"}, "char_2": {"skin": None}})
    assert realistic_skins(None)
    print("SELF-TEST OK")


def main(argv):
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/e1b_data")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--p-no-repose", type=float, default=0.3)
    ap.add_argument("--summary", metavar="DIR")
    ap.add_argument("--recheck", metavar="DIR", help="re-apply fixed checks to generated samples")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--assets", choices=("synthetic", "pack"), default="synthetic",
                    help="pack = MPFB makehuman_system_assets (skins, hair, eyes, clothes)")
    ap.add_argument("--hdri-dir", default="", help="folder of .exr / .hdr environment maps")
    ap.add_argument("--only-object", choices=sorted(OBJECTS), default=None, help="testing only")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.recheck:
        return recheck(Path(a.recheck))
    if a.summary:
        return summary(Path(a.summary))
    a.out = str(Path(a.out).resolve())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    man = Path(a.out) / "manifest.jsonl"
    vf = Path(a.out) / "asset_version.txt"     # one dataset = one asset + generator version
    tag = f"{asset_version(a)} {GEN_VERSION}"
    if vf.exists() and vf.read_text().strip() != tag:
        raise SystemExit(f"{a.out} holds '{vf.read_text().strip()}', this run would add '{tag}': "
                         f"use a new --out folder")
    vf.write_text(tag + "\n")
    done = {json.loads(l)["n"] for l in man.read_text().splitlines() if l.strip()} if man.exists() else set()
    for n in range(a.start, a.start + a.n):
        if n in done:
            continue
        try:
            rec = one_sample(n, a, None)
        except Exception as e:  # noqa: BLE001
            import traceback  # noqa: PLC0415
            traceback.print_exc()
            rec = {"n": n, "id": f"sample_{n:05d}", "ok": False, "error": repr(e), "checks": {}}
        with man.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"sample {n}: ok={rec['ok']} {rec.get('object')} "
              f"{rec.get('pose_before')}->{rec.get('pose_after')} "
              f"{ {k: v for k, v in rec.get('checks', {}).items() if not v} }")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
