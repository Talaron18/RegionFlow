"""E3g — the renderer's part graph for the 30 frozen E3r scenes, BEFORE state (MODERN_BASE_EVAL.md
"E3g"). Needs Blender's `bpy` (5.2); CPU is enough (one 1-sample ID render per scene):

    python bench/e3_graph.py                    # all 30 -> runs/e3/scenes/<id>/graph_before.json
    python bench/e3_graph.py --only e3_002      # one scene

Per scene: open scene.blend (the BEFORE state the map builder also starts from; the new object
is hidden there), label slots from slots.json, render the flat-colour ID map, take amodal masks,
and write e0_render.graph(): instances, parts (kind / garment / part / side, visible and amodal
pixel counts), edges (part_of, attached_to, occludes); the ID map is kept as graph_before_id.png. Joints are added on the CPU side from
scene.json (bench/e3_editor.py graph_scene), not here. Internal names (char_N) stay in this file;
the LLM-facing prompt renames them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "runs" / "e3" / "scenes"


def meta_of(key):
    """Part metadata from a slot key, exactly as e1b_gen.label builds it."""
    inst, tail = key.split(".", 1)
    kind = "cloth" if "." in tail else "body"
    garment, part = tail.split(".", 1) if kind == "cloth" else (None, tail)
    base, side = part.rsplit("_", 1) if part.endswith(("_L", "_R")) else (part, "")
    return {"instance": inst, "kind": kind, "garment": garment, "part": base, "side": side}


def one(sdir: Path):
    import bpy  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from e0_render import amodal_masks, graph, palette, render_id  # noqa: PLC0415
    sl = json.loads((sdir / "slots.json").read_text())
    bpy.ops.wm.open_mainfile(filepath=str(sdir / "scene.blend"))
    scene = bpy.context.scene
    objs_slots = [(bpy.data.objects[n], {int(k): v for k, v in m.items()}) for n, m in sl["objects"].items()]
    for ob, _ in objs_slots:
        if ob.name.startswith("obj_") and not ob.hide_render:
            raise SystemExit(f"{sdir.name}: the new object {ob.name} is visible in the BEFORE scene")
    live = [(ob, s) for ob, s in objs_slots if not ob.hide_render]
    meta = {k: meta_of(k) for _, s in live for k in s.values()}
    pal = dict(zip(sorted(meta), palette(len(meta))))
    floor = bpy.data.objects["floor"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "id.png"
        render_id(scene, live, pal, scene.world, floor, p)
        idmap = np.asarray(Image.open(p).convert("RGB"))
        Image.fromarray(idmap).save(sdir / "graph_before_id.png")     # joint visibility reads it
    bpy.context.view_layer.update()
    masks = amodal_masks(live, scene.camera, scene, bpy.context.evaluated_depsgraph_get())
    g = graph(meta, pal, masks, idmap, [], [])
    g["source"] = {"script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12],
                   "e0_render_sha": hashlib.sha256((ROOT / "bench" / "e0_render.py").read_bytes()).hexdigest()[:12]}
    (sdir / "graph_before.json").write_text(json.dumps(g, indent=1))
    keys = sorted(k for k in meta)
    slot_keys = sorted({v for n, m in sl["objects"].items() if not n.startswith("obj_") for v in m.values()})
    assert keys == slot_keys, (sdir.name, set(keys) ^ set(slot_keys))
    return len(g["parts"]), len(g["edges"])


def main(argv=None):
    from e0_render import use_blender_pillow  # noqa: PLC0415
    use_blender_pillow()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--scenes", default=str(SCENES))
    a = ap.parse_args(argv)
    ids = json.loads((ROOT / "runs" / "e3" / "cases.json").read_text())["ids"]
    if a.only:
        ids = [i for i in ids if i == a.only]
    for i in ids:
        n_p, n_e = one(Path(a.scenes) / i)
        print(f"{i}: {n_p} parts, {n_e} edges")


if __name__ == "__main__":
    main()
