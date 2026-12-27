"""E4j scene generator (NEXT_STAGE.md §8; rule in MODERN_BASE_EVAL.md "E4j"). Blender 5.2 + MPFB2,
or the `bpy` wheel (works in the cloud container: pip install bpy==5.2.2, MPFB2 copied into
bpy.utils.user_resource('EXTENSIONS')/user_default/mpfb):

    python bench/e4j_gen.py --out runs/e4j/scenes --n 40 [--samples 32] [--res 768]

One scene = one E1b scene (bench/e1b_gen.build_scene: 2-4 MPFB people, camera aimed at the
target) plus one prop on the floor, everyone's arms in rest poses (in each person's BODY frame,
unlike E1b's world-frame poses), then ONE arm of the target moved:
  canonical (10)     an E1b target pose + the generator's jitter (parity check: a keyword
                     table gets these right)
  hip / head / across / reach (17)   a wrist goal from the scene (own hip, top of own head,
                     other shoulder, the nearest person's nearer shoulder), 2-bone IK, bone
                     lengths fixed, elbow toward a fixed pole per task
  point_person / point_object / side_out (13)   a straight arm toward the nearest person's
                     head / the floor prop / straight out to the side at shoulder height
`reach` falls back to `point_person` when the shoulder is out of reach (recorded).
Rendered twice (before / after) from one camera; the joints are read back from the posed rig,
so the scored truth is what was rendered.

Per scene, <out>/e4j_NNN/: scene.json, before_rgb.png, after_rgb.png, before_labelled.png
(person ids at their heads, for the VLM variant); one line per scene in manifest.jsonl.
`ok` = the rendered arm is within 1 cm of the planned one and nothing else moved.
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
import e1b_gen as G  # noqa: E402
import e4j_editor as J  # noqa: E402

GEN_VERSION = "e4j-2026-12-08a"
FLOOR_PROPS = {"ball": 0.11, "book": 0.11, "mug": 0.05, "bottle": 0.11}   # kind -> root height


def one_scene(n, task, a):
    import bpy  # noqa: PLC0415
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415
    from e0_render import render_rgb  # noqa: PLC0415
    rng = random.Random(a.seed * 1_000_003 + n)
    scene, cam, chars, floor, world, tgt = G.build_scene(rng, a, None)
    side = rng.choice("LR")
    s = side.lower()
    insts = sorted(chars)
    pids = [f"p{i + 1}" for i in range(len(insts))]
    rng.shuffle(pids)
    pid_of = dict(zip(insts, pids))
    # everyone's arms at rest, in their own body frame (jitter as E1b's rest arms)
    for inst, c in chars.items():
        for ss in "LR":
            if inst == tgt and ss == side:
                u, f = J.canon_dirs(rng.choice(J.REST_POSES), ss)
            else:
                u, f = J.canon_dirs(rng.choice(J.REST_POSES), ss, rng, 0.12)
            G.pose_arm_body(c["rig"], ss.lower(), u, f)
    trig = chars[tgt]["rig"]
    o, yaw = list(trig.location), G.rig_yaw(trig)
    inst_of = {v: k for k, v in pid_of.items()}

    def body_dump():
        d = G.joint_dump(chars, cam, scene)
        return d, {pid_of[i]: {k: J.world_to_body(v, o, yaw) for k, v in p["joints"].items()}
                   for i, p in d["persons"].items()}

    moved_closer = 0.0
    if task == "reach":
        # the hand goes on the nearest person's shoulder: use the arm on their side, and if
        # the shoulder is out of reach, that person steps closer (5 cm at a time; origins
        # stay >= 0.5 m apart); still out of reach -> point_person (recorded)
        _, bj = body_dump()
        T, others = bj[pid_of[tgt]], {q: v for q, v in bj.items() if q != pid_of[tgt]}
        q = J.nearest_person(T, others)
        side = "L" if others[q]["neck"][0] > T["neck"][0] else "R"
        s = side.lower()
        rq = chars[inst_of[q]]["rig"]
        for _ in range(16):
            _, bj = body_dump()
            T, others = bj[pid_of[tgt]], {qq: v for qq, v in bj.items() if qq != pid_of[tgt]}
            if J.reach_ok(T, others, side) or J.nearest_person(T, others) != q:
                break
            dx, dy = trig.location.x - rq.location.x, trig.location.y - rq.location.y
            dist = math.hypot(dx, dy)
            step = min(0.05, dist - 0.5)
            if step <= 1e-3:
                break
            rq.location.x += dx / dist * step
            rq.location.y += dy / dist * step
            moved_closer += step
    # one prop on the floor, anywhere inside the image and not under a person
    kind = rng.choice(sorted(FLOOR_PROPS))
    col = rng.choice(sorted(G.COLOURS))
    root, _ = G.make_prop(kind, col, "obj_1")
    from e0_render import project  # noqa: PLC0415
    W0, H0 = scene.render.resolution_x, scene.render.resolution_y
    feet = [(c["rig"].location.x, c["rig"].location.y) for c in chars.values()]
    for _ in range(300):
        pb = [rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 3.0), FLOOR_PROPS[kind]]
        w = J.body_to_world(pb, o, yaw)
        if min(math.hypot(w[0] - fx, w[1] - fy) for fx, fy in feet) < 0.4:
            continue
        root.location = tuple(w)
        bpy.context.view_layer.update()
        px, z = project(cam, scene, bpy.context.evaluated_depsgraph_get(), np.array([list(root.location)]))
        if z[0] > 0 and 0.05 * W0 <= px[0, 0] <= 0.95 * W0 and 0.05 * H0 <= px[0, 1] <= 0.95 * H0:
            break
    obj_w = [float(v) for v in root.location]
    objects = [{"id": f"{kind}_1", "kind": kind, "colour": col, "position": obj_w}]

    before = G.joint_dump(chars, cam, scene)
    bj = {pid_of[i]: {k: J.world_to_body(v, o, yaw) for k, v in p["joints"].items()}
          for i, p in before["persons"].items()}
    T = bj[pid_of[tgt]]
    others = {q: v for q, v in bj.items() if q != pid_of[tgt]}
    spec_task = task
    if task == "reach" and not J.reach_ok(T, others, side):
        spec_task = "point_person"
    obj_b = objects[0] | {"position": J.world_to_body(obj_w, o, yaw)}
    spec, E, W = J.task_goal(spec_task, side, T, others, obj_b, rng)
    if spec_task != task:
        spec["fallback_from"] = task
    if moved_closer:
        spec["neighbour_moved_closer_m"] = round(moved_closer, 3)
    S = np.asarray(T[f"shoulder_{side}"])
    G.pose_arm_body(trig, s, tuple(E - S), tuple(W - E))
    after = G.joint_dump(chars, cam, scene)

    # checks: the rendered arm is the planned one; nothing else moved
    aj = {k: J.world_to_body(v, o, yaw) for k, v in after["persons"][tgt]["joints"].items()}
    planned = max(float(np.linalg.norm(aj[f"elbow_{side}"] - E)),
                  float(np.linalg.norm(aj[f"wrist_{side}"] - W)))
    moved_ok = {f"elbow_{side}", f"wrist_{side}", f"hand_end_{side}"}
    others_moved = max(float(np.linalg.norm(np.subtract(after["persons"][i]["joints"][k], v)))
                       for i, p in before["persons"].items() for k, v in p["joints"].items()
                       if not (i == tgt and k in moved_ok))
    L_b = before["persons"][tgt]["bone_lengths"]
    L_a = after["persons"][tgt]["bone_lengths"]
    len_change = max(abs(L_b[k] - L_a[k]) for k in L_b)
    W2 = after["persons"][tgt]["joints_2d"]
    res = before["camera"]["res"]
    inside = lambda xy: 0 <= xy[0] < res[0] and 0 <= xy[1] < res[1]  # noqa: E731
    checks = {"planned_vs_rendered": planned <= 0.01, "nothing_else_moved": others_moved <= 1e-4,
              "lengths_kept": len_change <= 1e-4}
    detail = {"planned_vs_rendered_m": round(planned, 5), "others_moved_m": round(others_moved, 6),
              "length_change_m": round(len_change, 6),
              "wrist_in_frame_before": inside(before["persons"][tgt]["joints_2d"][f"wrist_{side}"]),
              "wrist_in_frame_after": inside(W2[f"wrist_{side}"]),
              "object_in_frame": None}
    sid = f"e4j_{n:03d}"
    out = Path(a.out) / sid
    out.mkdir(parents=True, exist_ok=True)

    # renders (after first: the rig is in the after pose now), then back to before
    render_rgb(scene, out / "after_rgb.png", a.samples)
    G.pose_arm_body(trig, s, tuple(T[f"elbow_{side}"] - S),       # restore the before arm
                    tuple(T[f"wrist_{side}"] - T[f"elbow_{side}"]))
    back = G.joint_dump(chars, cam, scene)
    restore = max(float(np.linalg.norm(np.subtract(back["persons"][i]["joints"][k], v)))
                  for i, p in before["persons"].items() for k, v in p["joints"].items())
    checks["before_restored"] = restore <= 1e-3
    detail["before_restored_m"] = round(restore, 6)
    render_rgb(scene, out / "before_rgb.png", a.samples)

    # object in frame (projected root)
    px, z = project(cam, scene, bpy.context.evaluated_depsgraph_get(), np.array([obj_w]))
    detail["object_in_frame"] = bool(z[0] > 0 and inside(px[0]))

    # labelled before image (VLM variant): id above each head
    im = Image.open(out / "before_rgb.png").convert("RGB")
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=max(16, res[1] // 28))
    except TypeError:
        font = ImageFont.load_default()
    for inst, p in before["persons"].items():
        x, y = p["joints_2d"]["head_top"]
        t = pid_of[inst]
        bb = dr.textbbox((0, 0), t, font=font)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        x0, y0 = x - w / 2, y - h - 14
        dr.rectangle((x0 - 4, y0 - 3, x0 + w + 4, y0 + h + 6), fill=(0, 0, 0))
        dr.text((x0, y0), t, fill=(255, 255, 255), font=font)
    im.save(out / "before_labelled.png")

    persons = {}
    for inst in insts:
        b, af = before["persons"][inst], after["persons"][inst]
        persons[pid_of[inst]] = {"inst": inst, "origin": b["origin"], "yaw": b["yaw"],
                                 "joints_before": b["joints"], "joints_after": af["joints"],
                                 "joints_2d_before": b["joints_2d"], "joints_2d_after": af["joints_2d"],
                                 "bone_lengths_before": b["bone_lengths"],
                                 "bone_lengths_after": af["bone_lengths"]}
    rec = {"id": sid, "n": n, "seed": a.seed, "gen_version": GEN_VERSION,
           "asset_version": G.asset_version(a), "task": spec, "target": pid_of[tgt], "arm": side,
           "instruction": J.instruction(spec, pid_of[tgt], side, objects[0]),
           "persons": persons, "objects": objects, "camera": before["camera"],
           "checks": checks, "checks_detail": detail, "ok": all(checks.values())}
    (out / "scene.json").write_text(json.dumps(rec, indent=1))
    return {k: rec[k] for k in ("id", "n", "task", "target", "arm", "instruction", "checks",
                                "checks_detail", "ok")}


def main(argv):
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(J.SCENES))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=J.N_SCENES)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261208, help="≠ E1b's 20261202: held-out scenes")
    ap.add_argument("--assets", choices=("synthetic", "pack"), default="synthetic")
    ap.add_argument("--hdri-dir", default="")
    a = ap.parse_args(argv)
    a.out = str(Path(a.out).resolve())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    man = Path(a.out) / "manifest.jsonl"
    vf = Path(a.out) / "gen_version.txt"
    tag = f"{G.asset_version(a)} {GEN_VERSION} seed={a.seed}"
    if vf.exists() and vf.read_text().strip() != tag:
        raise SystemExit(f"{a.out} holds '{vf.read_text().strip()}', this run is '{tag}': use a new --out")
    vf.write_text(tag + "\n")
    sched = J.schedule(a.seed)
    done = {json.loads(ln)["n"] for ln in man.read_text().splitlines() if ln.strip()} if man.exists() else set()
    for n in range(a.start, a.start + a.n):
        if n in done:
            continue
        task = sched[n % len(sched)]
        try:
            rec = one_scene(n, task, a)
        except Exception as e:  # noqa: BLE001
            import traceback  # noqa: PLC0415
            traceback.print_exc()
            rec = {"id": f"e4j_{n:03d}", "n": n, "ok": False, "error": repr(e), "task": {"type": task}}
        with man.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"scene {n}: ok={rec['ok']} {rec['task']} {rec.get('instruction', '')} "
              f"{rec.get('checks_detail', '')}", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
