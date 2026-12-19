"""E3r — the full pipeline on renders (MODERN_BASE_EVAL.md "E3r"; NEXT_STAGE.md §8). CPU harness
plus the GPU generation step. Order:

    # 0. scenes (user's machine, pack + HDRI): bench/e3_gen.py --out runs/e3/scenes --n 60 ...
    python bench/e3_editor.py --freeze                 # the first 30 ok scenes -> runs/e3/cases.json
    python bench/e3_map.py --truth                     # oracle arm O + builder check (IoU >= 0.98)
    # 1. the plan (LLM; Sonnet passed E4 and E4j): prompts out, answers in
    python bench/e3_editor.py --dump-prompts runs/e3/prompts
    python bench/e3_editor.py --import-answers FILE --tag sonnet --model sonnet
    python bench/e3_editor.py --plan-report --tag sonnet        # person / arm / object / joints vs truth
    python bench/e3_map.py --answers runs/e3/answers_sonnet.jsonl --tag sonnet   # pipeline arm P maps
    # 2. images (GPU). Early stop: O on the first 3 cases, viewed, before the rest
    python bench/e3_editor.py --generate --arm O --limit 3
    python bench/e3_editor.py --generate --arm O
    python bench/e3_editor.py --generate --arm P --tag sonnet
    python bench/e3_editor.py --generate --arm klein
    python bench/e3_editor.py --generate --arm qwen --qwen-nf4-dir <dir>
    python bench/e3_editor.py --generate --arm PL --tag sonnet --lora <E1b LoRA dir>
    # 3. one blind sitting (160 panels), then the reading
    python bench/e3_editor.py --panels --tag sonnet
    python bench/e3_editor.py --score
    # 4. amendment 3 (2026-12-09, after sitting 1): arm OL = oracle map + the LoRA; sitting 2 = OL + PL
    #    (re-shown, new ids and order) + the 10 truth panels, so the plan's cost under the LoRA is
    #    judged in one sitting where OL and PL look alike
    python bench/e3_editor.py --generate --arm OL --lora <E1b LoRA dir>
    python bench/e3_editor.py --panels --sitting 2
    python bench/e3_editor.py --score --sitting 2
    # 5. E3q (sitting 3: F, Q, Q2), E3q2 (sitting 4: F re-judged, QT, QE) and E3q-n (sitting 5: F, Q on
    #    60 new cases, runs/e3/cases_n.json): MODERN_BASE_EVAL "E3q", "E3q2 / E3q-n"
    python bench/e3_editor.py --generate --arm QT && python bench/e3_editor.py --generate --arm QE
    python bench/e3_editor.py --panels --sitting 4 && python bench/e3_editor.py --score --sitting 4
    python bench/e3_editor.py --freeze --cases cases_n.json --scenes runs/e3/scenes_n
    python bench/e3_editor.py --generate --arm F --cases cases_n.json   # then --arm Q
    python bench/e3_editor.py --panels --sitting 5 && python bench/e3_editor.py --score --sitting 5
    # 6. E3t (MODERN_BASE_EVAL "E3t", user override): Q2, QT, N on cases_n; scored automatically
    python bench/e3_editor.py --generate --arm Q2 --cases cases_n.json   # then --arm QT, --arm N
    python bench/e3q_paint_shape.py --e3t
    # 7. E3o (MODERN_BASE_EVAL "E3o", user request): SX, MX on cases_n; scored automatically
    python bench/e3_editor.py --generate --arm SX --cases cases_n.json   # then --arm MX
    python bench/e3q_paint_shape.py --e3o
    # 8. look arms (2026-12-19, descriptive): OL with only the model changed; then bench/e3_look.py
    python bench/e3_editor.py --generate --arm OB
    python bench/e3_editor.py --generate --arm OD --lora <E1d LoRA dir>
    python bench/e3_editor.py --generate --arm OR --lora <E1r LoRA dir>
    python bench/e3_look.py --arms O OB OL OD OR PL
    python bench/e3_editor.py --self-test

Arms: P = LLM plan -> builder R + map -> E1b-zero inpaint; O = the rendered after arm through the
same builder and inpaint (oracle plan); klein / qwen = instruction-only editors on the whole
image (the arm-T "plain" call); PL = P's map through the E1b-trained LoRA (arm C of E1b trained:
klein-base-4B + final LoRA, 28 steps, guidance 4.0; secondary test, PL vs P); OL = the oracle map
(O's R + map) through the same LoRA and settings as PL (amendment 3, sitting 2: OL vs PL); truth = the rendered after image, on 10 cases (judge calibration).
P and O get the same inpaint prompt (scene["e1b_prompt"] + MAP_SUFFIX): the map is the only
difference. The person is never given: the instruction names them by position in the image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4j_editor as J  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "e3"
SCENES = OUT / "scenes"
N_CASES = 30
N_TRUTH = 10
SHUFFLE_SEED = 20261209
OBJECT_KINDS = ("ball", "balloon", "book", "bottle", "candle", "flag", "microphone", "mug", "umbrella")
ARMS = ("P", "O", "klein", "qwen", "PL")      # sitting 1; PL: amendment 2026-12-09, before any PL image
ARMS2 = ("OL", "PL")                          # sitting 2; OL: amendment 3 2026-12-09, before any OL image
ARMS3 = ("F", "Q", "Q2")                      # sitting 3; E3q (MODERN_BASE_EVAL "E3q"), before any E3q image
ARMS4 = ("F", "QT", "QE")                     # sitting 4; E3q2 (MODERN_BASE_EVAL "E3q2"), before any QT / QE image
ARMS5 = ("F", "Q")                            # sitting 5; E3q-n: 60 new cases (cases_n.json), before any of their images
SITTING_ARMS = {1: ARMS, 2: ARMS2, 3: ARMS3, 4: ARMS4, 5: ARMS5}
SITTING_CASES = {5: "cases_n.json"}           # every other sitting: cases.json
PAINT_SITTINGS = (3, 4, 5)                    # E3q amendment 1: a separate true/false `paint` call on every panel
ATTN_MODE = {"F": "open", "Q": "cut", "Q2": "iso",          # bench/e3q_attn.py; all through the same wrapper
             "QT": "isotext", "QE": "refs",                 # E3q2: Q2 with the text kept; refs read only refs
             "N": "notext",                                 # E3t: refs cannot read the text, all else open
             "SX": "srcout", "MX": "mapout"}                # E3o: source / map cannot read the output, all else open
E3T_ARMS, E3T_CASES = ("Q2", "QT", "N"), "cases_n.json"     # E3t (MODERN_BASE_EVAL "E3t"): new renders on the new cases
E3O_ARMS = ("SX", "MX")                                     # E3o (MODERN_BASE_EVAL "E3o"): cases_n only, like N
ATTN_ARMS = tuple(ATTN_MODE)
STOCK_RERUN = "Os"                            # arm O re-generated with stock processors: reproduction check, not judged
# Look arms (2026-12-19, the user's request; descriptive, never in a sitting): OL with exactly one change, the
# model. OB = base-4B with no LoRA, OD = the E1d gated map LoRA (load_gated), OR = the E1r edit LoRA (adapter
# dropped, as in its sitting). Viewed with bench/e3_look.py.
LOOK_ARMS = ("OB", "OD", "OR")
BASE_REPO = "black-forest-labs/FLUX.2-klein-base-4B"
GEN_ARMS = ARMS + ("OL",) + ATTN_ARMS + (STOCK_RERUN,) + LOOK_ARMS
MAP_ARMS, LORA_ARMS = ("P", "O", "PL", "OL") + ATTN_ARMS + (STOCK_RERUN,) + LOOK_ARMS, ("PL", "OL")
ORACLE_ARMS = ("O", "OL") + ATTN_ARMS + (STOCK_RERUN,) + LOOK_ARMS   # use the oracle map / R
BREAK_DELTA = 6            # E3q: no_object + degraded up by >= 6 vs F = the cut breaks the model (per 30 cases)
N_CASES_N = 60             # E3q-n: new cases, scenes e3_060 on (fresh --start), none seen by any arm
F_AGREE = 24               # E3q2: F's paint call in sitting 4 should match sitting 3 on >= 24/30 (note only)
# rubric: E1's, plus `wrong_pose` (the instructed hand / arm pose not followed) after wrong_owner
VERDICTS = ("no_object", "wrong_owner", "wrong_pose", "anatomy", "residue", "identity", "off_target",
            "degraded", "clean")
LIMBS = ("unchanged", "moved", "added", "shared", "removed", "other")
EDIT_OK = ("clean", "off_target", "degraded")
BEAT_BC, BEAT_P, O_FLOOR, TRUTH_FLOOR, NONINF = 4, 0.05, 15, 8, 3
RERATE_AGREE = 24          # amendment 3: PL re-rated in sitting 2 should match sitting 1 on >= 24/30
JOINTS_SHOWN = ("shoulder_L", "elbow_L", "wrist_L", "hand_end_L", "shoulder_R", "elbow_R", "wrist_R",
                "hand_end_R", "hip_L", "hip_R", "pelvis", "neck", "head", "head_top")

SYSTEM = ("You plan edits to a 3D scene of people given as joint positions. You never change anything "
          "except what the instruction asks. Answer with one fenced JSON block and nothing important "
          "outside it.")
USER_TMPL = """Scene (JSON) of a rendered image. Persons are p1..pN (ids are arbitrary, not in image order). \
`image_x` is where the person's head is in the image, from 0 (left edge) to 1 (right edge). \
Each person's joints are in metres in THAT person's own body frame: origin on the floor under them, \
x = their own left, y = their forward, z = up. L / R in joint names are from the person's own point of view. \
`bone_lengths` are their arm bones; they do not change.

{scene}

Objects that can be added: {objects}.

Instruction: {instruction}

Plan the edit: which person, which of their arms, which object goes in that hand, and where that arm's \
elbow and wrist go (in that person's body frame) so the hand holds the object as instructed. Only the \
elbow and wrist of that arm move; the shoulder stays where it is, and a fixed step afterwards restores \
the bone lengths along the directions you give. Reply with one block exactly like this (example format \
only, not the answer):
```json
{{"person": "p1", "arm": "p1.arm_L", "object": "ball", "elbow": [0.25, 0.05, 1.20], "wrist": [0.30, 0.10, 0.95]}}
```"""


# ---------------------------------------------------------------- scenes
def read_jsonl(p):
    p = Path(p)
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def load_cases(scenes=None, cases="cases.json"):
    """A frozen case list (runs/e3/cases.json: the 30; cases_n.json: E3q-n's 60), each with its scene.json
    and folder. The scenes folder is the one stored in the case file, else --scenes, else runs/e3/scenes."""
    cf = json.loads((OUT / cases).read_text())
    root = Path(cf.get("scenes") or scenes or SCENES)
    if not root.is_absolute():
        root = ROOT / root
    ids = cf["ids"]
    out = []
    for i in ids:
        s = json.loads((root / i / "scene.json").read_text())
        s["_dir"] = str(root / i)
        out.append(s)
    return out


def body(scene, pid, key="joints_before"):
    P = scene["persons"][pid]
    return {k: J.world_to_body(v, P["origin"], P["yaw"]) for k, v in P[key].items()}


def scene_json(scene):
    persons = []
    for pid in sorted(scene["persons"], key=lambda q: int(q[1:])):
        P, b = scene["persons"][pid], body(scene, pid)
        persons.append({"id": pid, "image_x": P["image_x"],
                        "joints": {k: [round(float(x), 2) for x in b[k]] for k in JOINTS_SHOWN if k in b},
                        "bone_lengths": {k: round(v, 3) for k, v in P["bone_lengths_before"].items()}})
    return json.dumps({"persons": persons}, separators=(",", ":"))


def make_prompt(scene, graph=False):
    if graph:
        return GRAPH_TMPL.format(scene=graph_scene(scene), objects=", ".join(OBJECT_KINDS),
                                 instruction=scene["instruction"])
    return USER_TMPL.format(scene=scene_json(scene), objects=", ".join(OBJECT_KINDS),
                            instruction=scene["instruction"])


# ---------------------------------------------------------------- E3g: the full part graph as input
GRAPH_SYSTEM = ("You plan edits to a 3D scene of people given as a part graph. You never change anything "
                "except what the instruction asks. Answer with one fenced JSON block and nothing important "
                "outside it.")
GRAPH_TMPL = """Scene of a rendered image, as a part graph (JSON). Persons are p1..pN (ids are arbitrary, \
not in image order). `image_size` is [width, height] in pixels.
- `joints`: per joint, `body` = position in metres in THAT person's own body frame (origin on the floor \
under them, x = their own left, y = their forward, z = up); `image` = pixel position [x, y] in the image \
(x from the left edge, y from the top); `visible` = whether the camera sees that person at that point.
- `parts`: every body part and garment piece of the person, as [name, kind, visible_px, amodal_px]: \
kind is body or cloth; visible_px = pixels of it seen in the image, amodal_px = pixels it would cover \
with nothing in front of it. Cloth names are garment.part (e.g. outfit.forearm_L covers forearm_L).
- `edges`: [type, a, b(, px)]. part_of: a is attached below b in the body chain (hand_L part_of \
forearm_L ...). attached_to: garment piece a moves with body part b. occludes: a (one person) is in \
front of b (another person) over px pixels.
L / R in names are from the person's own point of view. `bone_lengths` are their arm bones; they do \
not change.

{scene}

Objects that can be added: {objects}.

Instruction: {instruction}

Plan the edit: which person, which of their arms, which object goes in that hand, and where that arm's \
elbow and wrist go (in that person's body frame) so the hand holds the object as instructed. Only the \
elbow and wrist of that arm move; the shoulder stays where it is, and a fixed step afterwards restores \
the bone lengths along the directions you give. Reply with one block exactly like this (example format \
only, not the answer):
```json
{{"person": "p1", "arm": "p1.arm_L", "object": "ball", "elbow": [0.25, 0.05, 1.20], "wrist": [0.30, 0.10, 0.95]}}
```"""
GRAPH_LEAKS = ("char_", "obj_", "joints_after", "target", "after")


def graph_scene(scene):
    """The renderer's BEFORE part graph (bench/e3_graph.py) with the joints added, in the prompt's
    ids: instances renamed char_N -> pN, palette colours dropped, `part_of person` edges folded into
    each person's part list (lossless), joints with body-frame 3D, image 2D and visibility."""
    from PIL import Image  # noqa: PLC0415
    d = Path(scene["_dir"])
    g = json.loads((d / "graph_before.json").read_text())
    idmap = np.asarray(Image.open(d / "graph_before_id.png").convert("RGB"))
    pid_of = {P["inst"]: pid for pid, P in scene["persons"].items()}
    owner = {tuple(p["colour"]): p["key"].split(".", 1)[0] for p in g["parts"]}

    def ren(key):
        inst, tail = key.split(".", 1)
        return f"{pid_of[inst]}.{tail}"
    H, W = idmap.shape[:2]
    persons = []
    for pid in sorted(scene["persons"], key=lambda q: int(q[1:])):
        P, b = scene["persons"][pid], body(scene, pid)
        jts = {}
        for k in sorted(P["joints_2d_before"]):
            x, y = P["joints_2d_before"][k]
            xi, yi = int(round(x)), int(round(y))
            vis = 0 <= xi < W and 0 <= yi < H and owner.get(tuple(int(v) for v in idmap[yi, xi])) == P["inst"]
            jts[k] = {"body": [round(float(v), 2) for v in b[k]], "image": [round(x), round(y)], "visible": bool(vis)}
        parts = [[p["key"].split(".", 1)[1], p["kind"], p["visible_px"], p["amodal_px"]]
                 for p in g["parts"] if p["instance"] == P["inst"]]
        persons.append({"id": pid, "joints": jts, "parts": parts,
                        "bone_lengths": {k: round(v, 3) for k, v in P["bone_lengths_before"].items()}})
    edges = []
    for e in g["edges"]:
        if e["type"] == "part_of" and "." not in e["b"]:
            continue                      # part_of the person: implied by the person's part list
        row = [e["type"], ren(e["a"]), ren(e["b"])]
        if "px" in e:
            row.append(e["px"])
        edges.append(row)
    out = json.dumps({"image_size": [W, H], "persons": persons, "edges": edges}, separators=(",", ":"))
    bad = [w for w in GRAPH_LEAKS if w in out]
    if bad:
        raise ValueError(f"{scene['id']}: graph prompt leaks {bad}")
    return out


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()[:16]


def parse_answer(text, scene):
    """Strict: one fenced JSON object, keys exactly person / arm / object / elbow / wrist."""
    m = J.FENCE.findall(J.strip_think(text))
    if len(m) != 1:
        return None, f"{len(m)} fenced JSON blocks"
    try:
        d = json.loads(m[0])
    except json.JSONDecodeError as e:
        return None, f"json: {e}"
    if not isinstance(d, dict) or set(d) != {"person", "arm", "object", "elbow", "wrist"}:
        return None, f"keys {sorted(d) if isinstance(d, dict) else type(d).__name__}"
    pid = str(d["person"]).strip()
    if pid not in scene["persons"]:
        return None, f"person {pid!r}"
    am = re.fullmatch(r"(p\d+)\.arm_([LR])", str(d["arm"]).strip())
    if not am or am.group(1) != pid:
        return None, f"arm {d['arm']!r}"
    if d["object"] not in OBJECT_KINDS:
        return None, f"object {d['object']!r}"
    pts = {}
    for k in ("elbow", "wrist"):
        v = d[k]
        if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                              and math.isfinite(x) for x in v)):
            return None, f"{k} {v!r}"
        pts[k] = [float(x) for x in v]
    return {"person": pid, "side": am.group(2), "object": d["object"], **pts}, None


def answers_path(tag):
    return OUT / f"answers_{tag}.jsonl"


# ---------------------------------------------------------------- plan report (descriptive)
def plan_score(scene, p):
    """Person / arm / object right; joint errors vs the rendered after arm (only when person
    and arm are right; lengths restored as the builder does)."""
    t, side = scene["target"], scene["arm"]
    r = {"person_ok": p["person"] == t, "side_ok": p["side"] == side, "object_ok": p["object"] == scene["object"]}
    if r["person_ok"] and r["side_ok"]:
        b, a = body(scene, t), body(scene, t, "joints_after")
        S = b[f"shoulder_{side}"]
        L1 = float(np.linalg.norm(b[f"elbow_{side}"] - S))
        L2 = float(np.linalg.norm(b[f"wrist_{side}"] - b[f"elbow_{side}"]))
        E, W = J.fix_lengths(S, p["elbow"], p["wrist"], L1, L2)
        r["wrist_err"] = round(float(np.linalg.norm(W - a[f"wrist_{side}"]) / (L1 + L2)), 3)
        r["elbow_err"] = round(float(np.linalg.norm(E - a[f"elbow_{side}"]) / (L1 + L2)), 3)
    return r


# ---------------------------------------------------------------- commands (CPU)
def cmd_freeze(a):
    root = Path(a.scenes or SCENES)
    man = sorted({r["n"]: r for r in read_jsonl(root / "manifest.jsonl")}.values(),   # last record per scene
                 key=lambda r: r["n"])
    ok = [r["id"] for r in man if r.get("ok")]
    extra = {}
    if a.cases == "cases.json":
        n_want, seed = N_CASES, SHUFFLE_SEED
    else:                                  # E3q-n: new scenes only, none in the first case list
        n_want, seed = N_CASES_N, SHUFFLE_SEED + 5
        old = json.loads((OUT / "cases.json").read_text())
        seen = set(old["ids"]) | {r[0] for r in old.get("not_ok", [])}
        if seen & {r["id"] for r in man} or any(r["n"] < old["of"] for r in man):
            raise SystemExit(f"{root} holds scenes from the first case list; E3q-n renders new ones (fresh --start)")
        extra = {"scenes": str(root.resolve().relative_to(ROOT)) if root.resolve().is_relative_to(ROOT) else str(root)}
    if len(ok) < n_want:
        raise SystemExit(f"only {len(ok)} ok scenes of {len(man)}; need {n_want}: generate more first")
    if (OUT / a.cases).exists():
        raise SystemExit(f"runs/e3/{a.cases} exists; the case list is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    ids = ok[:n_want]
    truth = sorted(random.Random(seed).sample(ids, N_TRUTH))
    (OUT / a.cases).write_text(json.dumps({"ids": ids, "truth_ids": truth, "of": len(man), **extra,
                                           "not_ok": [(r["id"], {k: v for k, v in r.get("checks", {}).items() if not v}
                                                       or r.get("error")) for r in man if not r.get("ok")]}, indent=1))
    print(f"frozen {len(ids)} of {len(man)} generated ({len(ok)} ok) -> {a.cases}; truth panels for {truth}")


def cmd_dump(a):
    d = Path(a.dump_prompts)
    d.mkdir(parents=True, exist_ok=True)
    (d / "SYSTEM.txt").write_text(GRAPH_SYSTEM if a.graph else SYSTEM)
    cs = load_cases(a.scenes)
    for s in cs:
        (d / f"{s['id']}.txt").write_text(make_prompt(s, a.graph))
    print(f"{len(cs)} prompts -> {d}")


def record(scene, raw, model, tag, graph=False):
    p, err = parse_answer(raw, scene)
    return {"id": scene["id"], "model": model, "tag": tag, "prompt_sha": sha(make_prompt(scene, graph)),
            "input": "graph" if graph else "joints", "raw": raw,
            "parsed": p, "parse_error": err}


def cmd_import(a):
    by = {s["id"]: s for s in load_cases(a.scenes)}
    path = answers_path(a.tag)
    if path.exists():
        raise SystemExit(f"{path} exists; not appending")
    recs = [record(by[r["id"]], r["raw"], a.model, a.tag, a.graph) for r in read_jsonl(a.import_answers)]
    if sorted(r["id"] for r in recs) != sorted(by):
        raise SystemExit("answers must cover the 30 cases exactly once")
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"{len(recs)} answers -> {path}; unparsed: {[r['id'] for r in recs if not r['parsed']]}")


def cmd_plan_report(a):
    by = {s["id"]: s for s in load_cases(a.scenes)}
    rows = []
    for r in read_jsonl(answers_path(a.tag)):
        rows.append((r["id"], plan_score(by[r["id"]], r["parsed"]) if r["parsed"] else {"unparsed": r["parse_error"]}))
    c = Counter()
    for _, x in rows:
        for k in ("person_ok", "side_ok", "object_ok"):
            c[k] += bool(x.get(k))
    we = [x["wrist_err"] for _, x in rows if "wrist_err" in x]
    print(f"{a.tag}: person {c['person_ok']}/{len(rows)}, arm {c['side_ok']}, object {c['object_ok']}, "
          f"unparsed {sum('unparsed' in x for _, x in rows)}; median wrist err vs the rendered arm "
          f"{np.median(we) if we else float('nan'):.3f} L (descriptive: the rendered pose is one of many right ones)")
    for i, x in rows:
        print(f"  {i} {x}")


# ---------------------------------------------------------------- generation (GPU)
def out_path(cid, arm):
    return OUT / "out" / f"{cid}_{arm}.png"


def lora_sha(d):
    """Hash of the LoRA weight files (logged with every PL output)."""
    fs = sorted(Path(d).glob("*.safetensors"))
    if not fs:
        raise SystemExit(f"no *.safetensors in {d}")
    h = hashlib.sha256()
    for f in fs:
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def no_edit_reason(d: Path, mtag):
    """Why a map arm leaves the source unedited: no R written (unparsed plan) or R empty (the
    planned arm and object are outside the image). Both count as the plan's failure."""
    from PIL import Image  # noqa: PLC0415
    f = d / f"R_{mtag}.png"
    if not f.exists():
        return "no plan"
    if not (np.asarray(Image.open(f)) >= 128).any():
        return "R empty"
    return None


def check_vs_f(arm, s, log, ids=None):
    """E3q2: QT / QE are judged against F images made earlier, so they must run with F's logged settings,
    diffusers and torch (everything but the attention routing); refused otherwise.
    E3t (ids given): matched against the F records of exactly those case ids (the sitting 5 F renders on
    cases_n), which must all agree; no F record for them, or F records that disagree, is refused."""
    if arm not in ("QT", "QE") and ids is None:
        return
    f = [r["settings"] for r in log if r.get("arm") == "F" and "settings" in r
         and (ids is None or r.get("id") in ids)]
    if not f:
        raise SystemExit(f"--arm {arm}: no F record to match")
    if ids is None:
        f = f[:1]
    norm = {json.dumps({k: v for k, v in x.items() if k != "attn"}, sort_keys=True) for x in f}
    if len(norm) > 1:
        raise SystemExit(f"--arm {arm}: F's logged settings differ across its records for these cases")
    want = {k: v for k, v in f[0].items() if k != "attn"}
    if want != s:
        diff = {k: (want.get(k), s.get(k)) for k in set(want) | set(s) if want.get(k) != s.get(k)}
        raise SystemExit(f"--arm {arm} must match F's logged settings / versions: {diff}")


def look_settings(arm, base, lora, repo, steps, guidance, ol):
    """Settings for a look arm: OL's logged settings with only the model changed (no LoRA for OB, the E1d
    gated LoRA for OD, the E1r edit LoRA for OR). Refuses the wrong LoRA kind, and any other difference from OL."""
    import render_adapter as ra  # noqa: PLC0415
    from map_lora import is_gated  # noqa: PLC0415
    lora = lora or None
    ra.refuse_adapter(lora, f"--arm {arm}")
    if arm == "OB" and lora:
        raise SystemExit("--arm OB is the base model: no --lora")
    if arm == "OD" and not is_gated(lora):
        raise SystemExit("--arm OD needs the E1d gated map LoRA dir (bench/map_lora.py MARKER)")
    if arm == "OR" and not ra.is_e1r(lora):
        raise SystemExit(f"--arm OR needs the E1r edit LoRA dir ({ra.E1R_MARKER})")
    s = dict(base, repo=repo, steps=steps, guidance=guidance)
    if arm == "OD":
        s = dict(s, lora=lora, lora_sha=lora_sha(lora))
    elif arm == "OR":
        s = dict(s, lora=lora, lora_sha=ra.weights_sha(lora),
                 e1r=json.loads((Path(lora) / ra.E1R_MARKER).read_text()))
    if ol is None:
        raise SystemExit(f"--arm {arm} is matched to OL: no OL record")
    model_keys = ("lora", "lora_sha", "e1r")
    diff = {k: (ol.get(k), s.get(k)) for k in set(s) | set(ol) if k not in model_keys and ol.get(k) != s.get(k)}
    if diff:
        raise SystemExit(f"--arm {arm} must match OL's settings except the model: {diff}")
    return s


def cmd_generate(a):
    from PIL import Image  # noqa: PLC0415
    import e1_inpaint as E1  # noqa: PLC0415
    cs = load_cases(a.scenes, a.cases)[:a.limit or None]
    (OUT / "out").mkdir(parents=True, exist_ok=True)
    log = (OUT / "generate.jsonl").open("a")
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    if a.arm in MAP_ARMS:
        if a.arm in ("P", "PL") and not a.tag:
            raise SystemExit(f"--arm {a.arm} needs --tag (the answers' tag)")
        s = json.loads((ROOT / "runs" / "e1" / "settings.json").read_text())     # E1b-zero, frozen 2026-12-01
        if a.arm in LOOK_ARMS:
            ol = [r["settings"] for r in read_jsonl(OUT / "generate.jsonl") if r.get("arm") == "OL" and "settings" in r]
            repo = ol[0]["repo"] if ol and a.repo_base == BASE_REPO else a.repo_base   # default: OL's own snapshot
            s = look_settings(a.arm, s, a.lora, repo, E1.E1B_STEPS, E1.E1B_GUIDANCE, ol[0] if ol else None)
        if a.arm in LORA_ARMS:                  # E1b trained arm C settings, pre-registered 2026-12-02
            import render_adapter as ra  # noqa: PLC0415
            from map_lora import is_gated  # noqa: PLC0415
            if is_gated(a.lora or None) or ra.is_e1r(a.lora or None) or ra.is_adapter(a.lora or None):
                raise SystemExit(f"--arm {a.arm} takes the E1b map LoRA only (use OD / OR for E1d / E1r)")
            if not a.lora:
                raise SystemExit(f"--arm {a.arm} needs --lora <the final E1b LoRA dir>")
            s = dict(s, repo=a.repo_base, steps=E1.E1B_STEPS, guidance=E1.E1B_GUIDANCE, lora=a.lora,
                     lora_sha=lora_sha(a.lora))
            if a.arm == "OL":                   # OL must differ from PL only in the map
                pl = [r["settings"] for r in read_jsonl(OUT / "generate.jsonl")
                      if r.get("arm") == "PL" and "settings" in r]
                diff = {k: (pl[0].get(k), s.get(k)) for k in set(s) | set(pl[0] if pl else {})
                        if k != "lora" and pl and pl[0].get(k) != s.get(k)}
                if not pl or diff:
                    raise SystemExit(f"OL settings must match PL's: {diff or 'no PL record'}")
        if a.arm in ATTN_ARMS + (STOCK_RERUN,):    # E3q: arm O's settings exactly; the attention routing is the only change
            import diffusers  # noqa: PLC0415
            import torch  # noqa: PLC0415
            o = [r["settings"] for r in read_jsonl(OUT / "generate.jsonl") if r.get("arm") == "O" and "settings" in r]
            if not o or o[0] != s:
                raise SystemExit(f"E3q arms must use arm O's logged settings: {o[0] if o else 'no O record'} vs {s}")
            s = dict(s, diffusers=diffusers.__version__, torch=torch.__version__)
            e3t = a.arm in E3T_ARMS + E3O_ARMS and a.cases == E3T_CASES
            if a.arm in ("N",) + E3O_ARMS and not e3t:
                raise SystemExit(f"--arm {a.arm} is pre-registered for --cases {E3T_CASES} only")
            check_vs_f(a.arm, s, read_jsonl(OUT / "generate.jsonl"), ids={c["id"] for c in cs} if e3t else None)
        pipe = E1.load_pipe(s["repo"], a.offload)
        if a.arm in ATTN_MODE:
            from e3q_attn import install  # noqa: PLC0415
            s = dict(s, attn=install(pipe.transformer, ATTN_MODE[a.arm]))
            print(f"E3q attention routing: {s['attn']}")
        if a.arm == "OD":                       # E1d: gate + mapiso mask, as e1_inpaint --followup map_gated
            from map_lora import load_gated  # noqa: PLC0415
            s = dict(s, **load_gated(pipe, s["lora"]))
        elif s.get("lora"):
            pipe.load_lora_weights(s["lora"])
            print(f"LoRA loaded from {s['lora']} (sha {s['lora_sha']})")
        mtag = "O" if a.arm in ORACLE_ARMS else a.tag
        for c in cs:
            p = out_path(c["id"], a.arm)
            if p.exists():
                continue
            d = Path(c["_dir"])
            src = np.asarray(Image.open(d / "source.png").convert("RGB"))
            why = no_edit_reason(d, mtag)
            if why:                                          # no plan / plan off-frame: no edit
                if a.arm in ORACLE_ARMS:
                    raise SystemExit(f"{d.name}: oracle {why}: run bench/e3_map.py --truth")
                Image.fromarray(src).save(p)
                log.write(json.dumps({"id": c["id"], "arm": a.arm, "no_edit": why, "script_sha": me}) + "\n")
                continue
            R = np.asarray(Image.open(d / f"R_{mtag}.png")) >= 128
            ref = np.asarray(Image.open(d / f"map_{mtag}.png").convert("RGB"))
            win = E1.crop_window([R], R.shape)
            prompt = c["e1b_prompt"] + E1.MAP_SUFFIX
            img = E1.inpaint(pipe, src, R, win, prompt, s["steps"], s["guidance"], ref_map=ref)
            Image.fromarray(img).save(p)
            log.write(json.dumps({"id": c["id"], "arm": a.arm, "map": mtag, "settings": s, "window": win,
                                  "prompt": prompt, "script_sha": me}) + "\n")
            log.flush()
            print(f"  {c['id']} {a.arm}: done")
        return
    # instruction-only editors, the arm-T "plain" call (fresh_cases.make_editor / edit)
    from flux2_klein_model import model_size  # noqa: PLC0415
    from fresh_cases import make_editor  # noqa: PLC0415
    from run_gate_c import case_seed  # noqa: PLC0415
    a.editor = "klein" if a.arm == "klein" else "qwen"
    ed = make_editor(a)
    for c in cs:
        p = out_path(c["id"], a.arm)
        if p.exists():
            continue
        img = Image.open(Path(c["_dir"]) / "source.png").convert("RGB")
        w, h = model_size(*img.size, area=1024 * 1024)
        e = ed(img.resize((w, h), Image.BICUBIC), c["instruction"], case_seed(c["id"], 0))
        e.convert("RGB").resize(img.size, Image.BICUBIC).save(p)
        log.write(json.dumps({"id": c["id"], "arm": a.arm, "instruction": c["instruction"],
                              "editor": a.editor, "script_sha": me}) + "\n")
        log.flush()
        print(f"  {c['id']} {a.arm}: done")


# ---------------------------------------------------------------- blind sitting
def sitting_dir(n):
    return OUT / ("blind" if n == 1 else f"blind{n}")


def cmd_panels(a):
    from PIL import Image  # noqa: PLC0415
    from attach_audit import panel  # noqa: PLC0415
    cases = SITTING_CASES.get(a.sitting, "cases.json")
    cs = {c["id"]: c for c in load_cases(a.scenes, cases)}
    truth_ids = json.loads((OUT / cases).read_text())["truth_ids"]
    arms = SITTING_ARMS[a.sitting]
    items = [(cid, arm, out_path(cid, arm)) for cid in cs for arm in arms]
    items += [(cid, "truth", Path(cs[cid]["_dir"]) / "target.png") for cid in truth_ids]
    miss = [str(p) for _, _, p in items if not p.exists()]
    if miss:
        raise SystemExit(f"missing outputs: {miss[:3]} ... ({len(miss)})")
    random.Random(SHUFFLE_SEED + (a.sitting - 1)).shuffle(items)
    d = sitting_dir(a.sitting)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ledger.json").exists():
        raise SystemExit(f"{d}/ledger.json exists; not overwriting a sitting")
    ledger, key = [], []
    for n, (cid, arm, p) in enumerate(items):
        c = cs[cid]
        pid = f"panel_{n:04d}" if a.sitting == 1 else f"s{a.sitting}_{n:04d}"   # ids never repeat across sittings
        panel(Image.open(Path(c["_dir"]) / "source.png"), Image.open(p), None, c["instruction"]).save(d / f"{pid}.png")
        row = {"panel": pid, "verdict": None, "limb": None, "notes": "", "instruction": c["instruction"]}
        if a.sitting in PAINT_SITTINGS:  # E3q amendment 1: map paint judged on every panel, whatever the verdict
            row["paint"] = None
        ledger.append(row)
        key.append({"panel": pid, "id": cid, "arm": arm})
    (d / "ledger.json").write_text(json.dumps(ledger, indent=1))
    (d / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(items)} panels -> {d}; verdicts, first that applies: {' > '.join(VERDICTS)}; "
          f"limb: {', '.join(LIMBS)}; do not open key.json")


def cmd_review_page(a):
    """review.html for checking Claude's blind first pass: panels in ledger order, no key."""
    import html  # noqa: PLC0415
    d = sitting_dir(a.sitting)
    parts = ["<html><body><p>Claude's blind first pass. Correct verdict/limb in ledger.json; append "
             "'user:' to notes for changes.</p>"]
    for x in json.loads((d / "ledger.json").read_text()):
        pt = f" / paint {x['paint']}" if "paint" in x else ""
        parts.append(f"<div><h3>{x['panel']} — <b>{x['verdict']}</b> / {x['limb']}{pt}</h3><p>claude first pass: "
                     f"{html.escape(x.get('notes') or '')}</p><img src=\"{x['panel']}.png\" width=\"1200\"></div><hr>")
    (d / "review.html").write_text("".join(parts) + "</body></html>")
    print(f"-> {d / 'review.html'}")


def edit_right(v):
    return v in EDIT_OK


def reading(er, b_pk, c_pk, b_pq, c_pq, b_ok, c_ok, b_oq, c_oq, truth_er):
    """E3r rule (MODERN_BASE_EVAL.md "E3r"), fixed before any E3r image."""
    beats = lambda b, c: b - c >= BEAT_BC and J.mcnemar_p(b, c) <= BEAT_P      # noqa: E731
    notes = []
    if truth_er is not None and truth_er < TRUTH_FLOOR:
        notes.append(f"judging strict: the rendered truth is edit-right on only {truth_er}/{N_TRUTH}")
    if er["O"] < O_FLOOR:
        return ("image side is the bottleneck on renders (oracle plan edit-right < "
                f"{O_FLOOR}/30): the pipeline is not judged", notes)
    p_wins = beats(b_pk, c_pk) and beats(b_pq, c_pq)
    o_wins = beats(b_ok, c_ok) and beats(b_oq, c_oq)
    if p_wins:
        r = "PASS: the full pipeline beats both instruction-only editors on renders"
        notes.append("LLM stage costs little (P >= O - 3)" if er["P"] >= er["O"] - NONINF
                     else f"LLM stage costs {er['O'] - er['P']} cases against the oracle plan")
        return r, notes
    if o_wins:
        return "LLM planning is the bottleneck: the oracle plan beats both editors, the LLM plan does not", notes
    return "FAIL: structure (even an oracle plan) does not beat instruction-only editors on these renders", notes


def reading_lora(b_lp, c_lp, pl_k, pl_q, main_pass):
    """Secondary rule for arm PL (MODERN_BASE_EVAL.md "E3r amendment 2", fixed before any PL image).
    The main reading stays on P. In-domain caveat: the LoRA was trained on renders from the same
    generator family and assets; a PL win does not reopen the E1b-trained KILL on photos."""
    beats = lambda b, c: b - c >= BEAT_BC and J.mcnemar_p(b, c) <= BEAT_P      # noqa: E731
    r = ("the LoRA helps the pipeline on renders (PL beats P)" if beats(b_lp, c_lp)
         else "no LoRA claim (PL does not beat P)")
    if not main_pass and beats(*pl_k) and beats(*pl_q):
        r += "; PL beats both editors where P does not: passes only with the in-domain LoRA, not the headline result"
    return r


def load_sitting(n):
    d = sitting_dir(n)
    led = {x["panel"]: x for x in json.loads((d / "ledger.json").read_text())}
    key = json.loads((d / "key.json").read_text())
    bad = [k["panel"] for k in key if led[k["panel"]]["verdict"] not in VERDICTS
           or led[k["panel"]]["limb"] not in LIMBS
           or (n in PAINT_SITTINGS and not isinstance(led[k["panel"]].get("paint"), bool))]
    if bad:
        raise SystemExit(f"sitting {n}: {len(bad)} panels without a valid verdict / limb"
                         f"{' / paint (true|false)' if n in PAINT_SITTINGS else ''}, e.g. {bad[:5]}")
    res = {}
    for k in key:
        x = led[k["panel"]]
        ok = edit_right(x["verdict"]) and x["limb"] not in ("added", "shared")
        res[(k["id"], k["arm"])] = (ok, x["verdict"], x.get("paint"))
    return res


def reading_ol(b_ol, c_ol, er_ol, er_pl, truth_er, pl_agree, pl_er1):
    """Amendment 3 rule (MODERN_BASE_EVAL.md "E3r amendment 3"), fixed before any OL image.
    b_ol / c_ol: cases OL right and PL wrong / PL right and OL wrong, both from sitting 2."""
    beats = lambda b, c: b - c >= BEAT_BC and J.mcnemar_p(b, c) <= BEAT_P      # noqa: E731
    notes = []
    if truth_er is not None and truth_er < TRUTH_FLOOR:
        notes.append(f"judging strict: the rendered truth is edit-right on only {truth_er}/{N_TRUTH}")
    if pl_agree < RERATE_AGREE or abs(er_pl - pl_er1) > NONINF:
        notes.append(f"re-rating unstable: PL agrees with sitting 1 on {pl_agree}/30, edit-right "
                     f"{er_pl} vs {pl_er1}; read the plan cost with care")
    if beats(b_ol, c_ol):
        r = f"the plan costs {er_ol - er_pl} cases under the LoRA (OL beats PL): planning is a bottleneck"
    elif er_pl >= er_ol - NONINF:
        r = "the plan costs little under the LoRA (PL >= OL - 3, OL does not beat PL)"
    else:
        r = f"inconclusive: OL leads PL by {er_ol - er_pl} but does not beat it by the rule"
    return r, notes


def reading_q(res_bc, er_bc, broke, truth_er, f_residue):
    """E3q rule (MODERN_BASE_EVAL.md "E3q"), fixed before any E3q image. Per cut arm X in (Q, Q2):
    res_bc[X] = (F residue and X not, X residue and F not); er_bc[X] = (F edit-right and X not,
    X edit-right and F not); broke[X] = X's no_object + degraded minus F's."""
    beats = lambda b, c: b - c >= BEAT_BC and J.mcnemar_p(b, c) <= BEAT_P      # noqa: E731
    notes, per = [], {}
    if truth_er is not None and truth_er < TRUTH_FLOOR:
        notes.append(f"judging strict: the rendered truth is edit-right on only {truth_er}/{N_TRUTH}")
    if f_residue < 10:
        notes.append(f"F has only {f_residue}/30 residue (arm O had 17 in sitting 1): little room to show a drop")
    for x in ("Q", "Q2"):
        if x not in res_bc:
            continue
        if beats(*er_bc[x]) or broke[x] >= BREAK_DELTA:
            per[x] = "broken"
        elif beats(*res_bc[x]):
            per[x] = "less paint"
        else:
            per[x] = "no drop"
    got = set(per.values())
    if "less paint" in got:
        xs = [x for x, v in per.items() if v == "less paint"]
        r = (f"PASS ({', '.join(xs)}): cutting the source-map path reduces map paint in zero-shot Klein; "
             "the circled block contributes to the mixing")
    elif got == {"no drop"} and per.get("Q2") == "no drop":
        r = ("KILL: no cut reduces map paint; the paint is not shown to come through the source-map block, "
             "so it comes from the output reading the map. This line ends here")
    elif got == {"no drop"}:            # amendment 2: Q alone leaves the two-hop path open, so it cannot KILL
        r = "inconclusive: Q shows no drop, but the two-hop path into the source is still open (Q2 not judged)"
    else:
        r = f"inconclusive: {per} (a broken arm says nothing about the block)"
    return r, per, notes


def cmd_score3(a):
    """Sitting 3 (E3q): F, Q, Q2 in one sitting, plus 10 truth."""
    res = load_sitting(3)
    ids = sorted({i for i, arm in res if arm != "truth"})
    t_ids = [i for i in ids if (i, "truth") in res]
    truth_er = sum(res[(i, "truth")][0] for i in t_ids) if t_ids else None
    arms = [x for x in ARMS3 if all((i, x) in res for i in ids)]
    resid = {x: {i: res[(i, x)][2] for i in ids} for x in arms}     # amendment 1: the `paint` field, not the verdict
    ok = {x: {i: res[(i, x)][0] for i in ids} for x in arms}
    bad = {x: sum(res[(i, x)][1] in ("no_object", "degraded") for i in ids) for x in arms}
    res_bc, er_bc, broke = {}, {}, {}
    for x in arms:
        print(f"{x:3s} paint {sum(resid[x].values()):2d}/30 (verdict residue {sum(res[(i, x)][1] == 'residue' for i in ids)})  edit-right {sum(ok[x].values()):2d}/30  "
              f"{dict(Counter(res[(i, x)][1] for i in ids))}")
        if x == "F":
            continue
        res_bc[x] = (sum(resid["F"][i] and not resid[x][i] for i in ids), sum(resid[x][i] and not resid["F"][i] for i in ids))
        er_bc[x] = (sum(ok["F"][i] and not ok[x][i] for i in ids), sum(ok[x][i] and not ok["F"][i] for i in ids))
        broke[x] = bad[x] - bad["F"]
        print(f"    residue F->{x}: b={res_bc[x][0]} c={res_bc[x][1]} p={J.mcnemar_p(*res_bc[x]):.4f}; "
              f"edit-right F vs {x}: b={er_bc[x][0]} c={er_bc[x][1]} p={J.mcnemar_p(*er_bc[x]):.4f}; "
              f"no_object+degraded {bad[x]} vs F {bad['F']}")
    if t_ids:
        print(f"truth edit-right {truth_er}/{len(t_ids)}")
    r, per, notes = reading_q(res_bc, er_bc, broke, truth_er, sum(resid["F"].values()))
    print("READING (E3q):", r)
    for n in notes:
        print("  note:", n)


def reading_q2(res_bc, er_bc, broke, truth_er, f_residue, f_agree):
    """E3q2 rule (MODERN_BASE_EVAL.md "E3q2 / E3q-n"), fixed before any QT / QE image. Per arm X in (QT, QE),
    against F as re-judged in the same sitting 4: res_bc[X] = (F paint and X not, X paint and F not);
    er_bc[X] = (F edit-right and X not, X edit-right and F not); broke[X] = X's no_object + degraded minus F's.
    Per arm: broken > less paint > more paint > no change. Whatever the label, sitting 4 is the last mask
    variant: no further arm is added after it (only E3q-n, already registered, follows)."""
    beats = lambda b, c: b - c >= BEAT_BC and J.mcnemar_p(b, c) <= BEAT_P      # noqa: E731
    notes, per = [], {}
    if truth_er is not None and truth_er < TRUTH_FLOOR:
        notes.append(f"judging strict: the rendered truth is edit-right on only {truth_er}/{N_TRUTH}")
    if f_residue < 10:
        notes.append(f"F has only {f_residue}/30 paint here: little room to show a drop")
    if f_agree is not None and f_agree < F_AGREE:
        notes.append(f"F re-judged unstable: its paint call matches sitting 3 on only {f_agree}/30")
    for x in ("QT", "QE"):
        if x not in res_bc:
            continue
        if beats(*er_bc[x]) or broke[x] >= BREAK_DELTA:
            per[x] = "broken"
        elif beats(*res_bc[x]):
            per[x] = "less paint"
        elif beats(*res_bc[x][::-1]):
            per[x] = "more paint"
        else:
            per[x] = "no change"
    mean = {
        ("QT", "less paint"): "closing source<->map and the references' reads of the output, with the text kept, "
                              "reduces paint (this does not single out the circled block from the output cells)",
        ("QT", "more paint"): "QT repeats Q2's paint rise with the text kept: the references' cut-off output reads "
                              "(shared with Q2) raise paint",
        ("QT", "broken"): "QT breaks with the text kept: Q2's break is not only the lost text reads",
        ("QT", "no change"): "giving the references the text back removes Q2's break and its paint rise, and "
                             "paint does not drop",
        ("QE", "less paint"): "blocking the references' reads of text and output reduces paint with source<->map "
                              "open: paint comes through the references' outside reads, not the circled block",
        ("QE", "more paint"): "QE repeats Q2's paint rise: the outside cut (shared with Q2), not the circled "
                              "block, caused it",
        ("QE", "broken"): "QE repeats Q2's break: the outside cut (shared with Q2), not the circled block, caused it",
        ("QE", "no change"): "the references' reads of text and output do not carry the paint",
    }
    for x, v in per.items():
        notes.append(f"{x} {v}: {mean[(x, v)]}")
    got = set(per.values())
    if "less paint" in got:
        xs = [x for x, v in per.items() if v == "less paint"]
        r = f"PASS ({', '.join(xs)}): a mask variant reduces map paint in zero-shot Klein"
    elif got and got != {"broken"}:
        r = "KILL (mask variants): no mask variant reduces map paint; no further attention-mask arm is tried"
    elif got:
        r = "VOID: both arms broken; no further attention-mask arm is tried"
    else:
        r = "no arm judged"
    return r, per, notes


def reading_qn(res_bc, er_bc, broke, truth_er, n, pooled=None):
    """E3q-n rule (MODERN_BASE_EVAL.md "E3q2 / E3q-n"), fixed before any E3q-n image: Q vs F on the n new
    cases ALONE (sitting 5). Pooling with sitting 3 would be optional stopping: the pooled 90 is a note.
    broken > less paint > no drop; `no drop` ends the source<->map line."""
    beats = lambda b, c: b - c >= BEAT_BC and J.mcnemar_p(b, c) <= BEAT_P      # noqa: E731
    notes = []
    if truth_er is not None and truth_er < TRUTH_FLOOR:
        notes.append(f"judging strict: the rendered truth is edit-right on only {truth_er}/{N_TRUTH}")
    if pooled is not None:
        b, c = pooled
        notes.append(f"pooled with sitting 3 (note only, not ruled): paint b={b} c={c} p={J.mcnemar_p(b, c):.4f}")
    if beats(*res_bc[::-1]):
        notes.append("Q raises paint over F on the new cases")
    if beats(*er_bc) or broke >= math.ceil(BREAK_DELTA * n / 30):
        return ("inconclusive: Q broken on the new cases (a broken arm says nothing about the block); the line "
                "still ends: no third look"), notes
    if beats(*res_bc):
        return ("PASS: cutting source<->map reduces map paint on new cases; the circled block contributes "
                "to the mixing (zero-shot Klein)"), notes
    return ("KILL: Q does not reduce map paint on new cases; the source<->map line ends here (no more cases, "
            "no more arms)"), notes


def paint_compare(res, ids, arms, base="F"):
    """Per arm: paint / edit-right counts printed; b/c pairs against `base` for paint and edit-right."""
    paint = {x: {i: res[(i, x)][2] for i in ids} for x in arms}
    ok = {x: {i: res[(i, x)][0] for i in ids} for x in arms}
    bad = {x: sum(res[(i, x)][1] in ("no_object", "degraded") for i in ids) for x in arms}
    res_bc, er_bc, broke = {}, {}, {}
    for x in arms:
        print(f"{x:3s} paint {sum(paint[x].values()):2d}/{len(ids)}  edit-right {sum(ok[x].values()):2d}/{len(ids)}  "
              f"{dict(Counter(res[(i, x)][1] for i in ids))}")
        if x == base:
            continue
        res_bc[x] = (sum(paint[base][i] and not paint[x][i] for i in ids), sum(paint[x][i] and not paint[base][i] for i in ids))
        er_bc[x] = (sum(ok[base][i] and not ok[x][i] for i in ids), sum(ok[x][i] and not ok[base][i] for i in ids))
        broke[x] = bad[x] - bad[base]
        print(f"    paint {base}->{x}: b={res_bc[x][0]} c={res_bc[x][1]} p={J.mcnemar_p(*res_bc[x]):.4f}; "
              f"edit-right {base} vs {x}: b={er_bc[x][0]} c={er_bc[x][1]} p={J.mcnemar_p(*er_bc[x]):.4f}; "
              f"no_object+degraded {bad[x]} vs {base} {bad[base]}")
    return paint, res_bc, er_bc, broke


def truth_of(res, ids):
    t_ids = [i for i in ids if (i, "truth") in res]
    t = sum(res[(i, "truth")][0] for i in t_ids) if t_ids else None
    if t_ids:
        print(f"truth edit-right {t}/{len(t_ids)}")
    return t


def cmd_score4(a):
    """Sitting 4 (E3q2): F re-judged, QT, QE, plus 10 truth. F's sitting-4 calls are the ones ruled on."""
    res = load_sitting(4)
    ids = sorted({i for i, arm in res if arm != "truth"})
    arms = [x for x in ARMS4 if all((i, x) in res for i in ids)]
    paint, res_bc, er_bc, broke = paint_compare(res, ids, arms)
    truth_er = truth_of(res, ids)
    try:
        r3 = load_sitting(3)
        f_agree = sum(r3[(i, "F")][2] == paint["F"][i] for i in ids)
        print(f"F paint: {sum(paint['F'].values())}/30 here, {sum(r3[(i, 'F')][2] for i in ids)}/30 in sitting 3, "
              f"same call on {f_agree}/30 (F's images were seen in sitting 3: blind only to the arm)")
    except (FileNotFoundError, SystemExit):
        f_agree = None
    r, per, notes = reading_q2(res_bc, er_bc, broke, truth_er, sum(paint["F"].values()), f_agree)
    print("READING (E3q2):", r)
    for n in notes:
        print("  note:", n)


def cmd_score5(a):
    """Sitting 5 (E3q-n): F and Q on the 60 new cases, plus 10 truth; ruled on these cases alone."""
    res = load_sitting(5)
    ids = sorted({i for i, arm in res if arm != "truth"})
    paint, res_bc, er_bc, broke = paint_compare(res, ids, ARMS5)
    truth_er = truth_of(res, ids)
    pooled = None
    try:
        r3 = load_sitting(3)
        i3 = sorted({i for i, arm in r3 if arm != "truth"})
        pooled = (res_bc["Q"][0] + sum(r3[(i, "F")][2] and not r3[(i, "Q")][2] for i in i3),
                  res_bc["Q"][1] + sum(r3[(i, "Q")][2] and not r3[(i, "F")][2] for i in i3))
    except (FileNotFoundError, SystemExit):
        pass
    r, notes = reading_qn(res_bc["Q"], er_bc["Q"], broke["Q"], truth_er, len(ids), pooled)
    print("READING (E3q-n):", r)
    for n in notes:
        print("  note:", n)


def cmd_reproduce(a):
    """E3q reproduction check (reported, not ruled): stored O vs stock re-run Os, Os vs F (kernel effect)."""
    from PIL import Image  # noqa: PLC0415
    for x, y in (("O", STOCK_RERUN), (STOCK_RERUN, "F")):
        diffs = []
        for c in load_cases(a.scenes):
            p, q = out_path(c["id"], x), out_path(c["id"], y)
            if p.exists() and q.exists():
                u = np.asarray(Image.open(p).convert("RGB"), np.int16)
                v = np.asarray(Image.open(q).convert("RGB"), np.int16)
                diffs.append((c["id"], int(np.abs(u - v).max()), float(np.abs(u - v).mean())))
        same = sum(d[1] == 0 for d in diffs)
        print(f"{x} vs {y}: {len(diffs)} pairs, identical {same}; mean |diff| median "
              f"{np.median([d[2] for d in diffs]) if diffs else float('nan'):.3f}; worst {sorted(diffs, key=lambda d: -d[2])[:3]}")


def cmd_score(a):
    if a.sitting == 5:
        return cmd_score5(a)
    if a.sitting == 4:
        return cmd_score4(a)
    if a.sitting == 3:
        return cmd_score3(a)
    if a.sitting == 2:
        return cmd_score2(a)
    res = load_sitting(1)
    ids = sorted({i for i, _ in res})
    er = {arm: sum(res[(i, arm)][0] for i in ids) for arm in ARMS}
    t_ids = [i for i in ids if (i, "truth") in res]
    truth_er = sum(res[(i, "truth")][0] for i in t_ids) if t_ids else None

    def bc(x, y):
        return (sum(res[(i, x)][0] and not res[(i, y)][0] for i in ids),
                sum(res[(i, y)][0] and not res[(i, x)][0] for i in ids))
    (b_pk, c_pk), (b_pq, c_pq), (b_ok, c_ok), (b_oq, c_oq), (b_po, c_po) = (
        bc("P", "klein"), bc("P", "qwen"), bc("O", "klein"), bc("O", "qwen"), bc("P", "O"))
    r, notes = reading(er, b_pk, c_pk, b_pq, c_pq, b_ok, c_ok, b_oq, c_oq, truth_er)
    for arm in ARMS:
        print(f"{arm:6s} edit-right {er[arm]:2d}/{len(ids)}  {dict(Counter(res[(i, arm)][1] for i in ids))}")
    if t_ids:
        print(f"truth  edit-right {truth_er}/{len(t_ids)}")
    for nm, (b, c) in (("P vs klein", (b_pk, c_pk)), ("P vs qwen", (b_pq, c_pq)), ("O vs klein", (b_ok, c_ok)),
                       ("O vs qwen", (b_oq, c_oq)), ("P vs O", (b_po, c_po))):
        print(f"{nm:11s} b={b} c={c} p={J.mcnemar_p(b, c):.4f}")
    print("READING:", r)
    for n in notes:
        print("  note:", n)
    b_lp, c_lp = bc("PL", "P")
    print(f"PL vs P     b={b_lp} c={c_lp} p={J.mcnemar_p(b_lp, c_lp):.4f}")
    for nm, (b, c) in (("PL vs klein", bc("PL", "klein")), ("PL vs qwen", bc("PL", "qwen"))):
        print(f"{nm:11s} b={b} c={c} p={J.mcnemar_p(b, c):.4f}  (reported; not a PASS route)")
    print("SECONDARY (LoRA):", reading_lora(b_lp, c_lp, bc("PL", "klein"), bc("PL", "qwen"), r.startswith("PASS")))


def cmd_score2(a):
    """Sitting 2: OL vs PL in one sitting. OL vs the editors crosses sittings: reported, not ruled."""
    res, res1 = load_sitting(2), load_sitting(1)
    ids = sorted({i for i, arm in res if arm != "truth"})
    er = {arm: sum(res[(i, arm)][0] for i in ids) for arm in ARMS2}
    t_ids = [i for i in ids if (i, "truth") in res]
    truth_er = sum(res[(i, "truth")][0] for i in t_ids) if t_ids else None
    b = sum(res[(i, "OL")][0] and not res[(i, "PL")][0] for i in ids)
    c = sum(res[(i, "PL")][0] and not res[(i, "OL")][0] for i in ids)
    pl_er1 = sum(res1[(i, "PL")][0] for i in ids)
    agree = sum(res[(i, "PL")][0] == res1[(i, "PL")][0] for i in ids)
    for arm in ARMS2:
        print(f"{arm:6s} edit-right {er[arm]:2d}/{len(ids)}  {dict(Counter(res[(i, arm)][1] for i in ids))}")
    if t_ids:
        t1 = sum(res1[(i, "truth")][0] for i in t_ids)
        print(f"truth  edit-right {truth_er}/{len(t_ids)} (sitting 1: {t1})")
    print(f"OL vs PL    b={b} c={c} p={J.mcnemar_p(b, c):.4f}")
    print(f"PL re-rated: {er['PL']}/30 here, {pl_er1}/30 in sitting 1, same call on {agree}/30")
    for ed in ("klein", "qwen"):
        bb = sum(res[(i, "OL")][0] and not res1[(i, ed)][0] for i in ids)
        cc = sum(res1[(i, ed)][0] and not res[(i, "OL")][0] for i in ids)
        print(f"OL vs {ed:5s} b={bb} c={cc} p={J.mcnemar_p(bb, cc):.4f}  (across sittings; reported, not ruled)")
    r, notes = reading_ol(b, c, er["OL"], er["PL"], truth_er, agree, pl_er1)
    print("READING (amendment 3):", r)
    for n in notes:
        print("  note:", n)


# ---------------------------------------------------------------- self-test
def fake_case(cid="e3_900", target="p2", side="L", rng=None):
    rng = rng or np.random.default_rng(0)
    persons = {}
    for k, pid in enumerate(("p1", "p2", "p3")):
        jb = {"shoulder_L": [0.18, 0, 1.45], "elbow_L": [0.2, 0, 1.15], "wrist_L": [0.21, 0.02, 0.9],
              "hand_end_L": [0.21, 0.03, 0.8], "shoulder_R": [-0.18, 0, 1.45], "elbow_R": [-0.2, 0, 1.15],
              "wrist_R": [-0.21, 0.02, 0.9], "hand_end_R": [-0.21, 0.03, 0.8], "hip_L": [0.1, 0, 0.95],
              "hip_R": [-0.1, 0, 0.95], "pelvis": [0, 0, 0.97], "neck": [0, 0, 1.55], "head": [0, 0.02, 1.65],
              "head_top": [0, 0.02, 1.8]}
        org, yaw = [k * 0.7 - 0.7, rng.uniform(-0.3, 0.3), 0.0], float(rng.uniform(-0.5, 0.5))
        w = {kk: list(J.body_to_world(v, org, yaw)) for kk, v in jb.items()}
        ja = dict(w)
        if pid == target:
            ja[f"elbow_{side}"] = list(J.body_to_world([0.45, -0.05, 1.55], org, yaw))
            ja[f"wrist_{side}"] = list(J.body_to_world([0.55, -0.1, 1.8], org, yaw))
        L = {f"upper_arm_{s}": 0.3 for s in "LR"} | {f"forearm_{s}": 0.25 for s in "LR"}
        persons[pid] = {"origin": org, "yaw": yaw, "image_x": 0.2 + 0.3 * k, "joints_before": w,
                        "joints_after": ja, "bone_lengths_before": L}
    return {"id": cid, "target": target, "arm": side, "object": "umbrella", "persons": persons,
            "instruction": "The person in the middle holds an open red umbrella in their left hand, "
                           "with the arm raised straight up.", "e1b_prompt": "x"}


def self_test():
    sc = fake_case()
    pr = make_prompt(sc)
    assert "The person in the middle" in pr and '"image_x":0.5' in pr and "umbrella" in pr
    assert '"target"' not in pr and "p2's body frame" not in pr       # the person is not given
    ok = '```json\n{"person": "p2", "arm": "p2.arm_L", "object": "umbrella", "elbow": [0.4, 0, 1.5], "wrist": [0.5, 0, 1.8]}\n```'
    p, e = parse_answer(ok, sc)
    assert p == {"person": "p2", "side": "L", "object": "umbrella", "elbow": [0.4, 0.0, 1.5], "wrist": [0.5, 0.0, 1.8]}, e
    for bad in (ok.replace('"p2.arm_L"', '"p1.arm_L"'), ok.replace('"umbrella"', '"sword"'),
                ok.replace('"person": "p2"', '"person": "p9"'), ok.replace("[0.5, 0, 1.8]", "[0.5, 0]"),
                ok + "\n" + ok, ok.replace('"object"', '"thing"')):
        assert parse_answer(bad, sc)[0] is None, bad
    # the truth arm scores zero error; another person / arm is flagged
    b = body(sc, "p2", "joints_after")
    tp = {"person": "p2", "side": "L", "object": "umbrella", "elbow": list(b["elbow_L"]), "wrist": list(b["wrist_L"])}
    r = plan_score(sc, tp)
    assert r["person_ok"] and r["side_ok"] and r["object_ok"]
    # fake after joints have other lengths than before: error = the length restoration only, small
    assert r["wrist_err"] < 0.2, r
    assert not plan_score(sc, tp | {"person": "p1"})["person_ok"]
    # an unparsed or off-frame plan leaves the source unedited instead of stopping the GPU run
    import tempfile  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        assert no_edit_reason(td, "x") == "no plan"
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(td / "R_x.png")
        assert no_edit_reason(td, "x") == "R empty"
        Image.fromarray(np.full((8, 8), 255, np.uint8)).save(td / "R_x.png")
        assert no_edit_reason(td, "x") is None
    # look arms: OL's settings with only the model changed; wrong LoRA kinds refused
    import render_adapter as ra  # noqa: PLC0415
    import map_lora  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dd, rr, bb = td / "e1d", td / "e1r", td / "e1b"
        for x in (dd, rr, bb):
            x.mkdir()
            (x / ra.WEIGHTS).write_bytes(b"w" + x.name.encode())
        (dd / map_lora.MARKER).write_text("{}")
        (rr / ra.E1R_MARKER).write_text('{"adapter": "a"}')
        base = {"feather": 4.0, "seed": 0, "strength": 1.0, "frozen": "2026-12-01", "repo": "distilled", "steps": 4,
                "guidance": 1.0}
        ol = dict(base, repo="B", steps=28, guidance=4.0, lora=str(bb), lora_sha="x")
        assert "lora" not in look_settings("OB", base, "", "B", 28, 4.0, ol)
        assert look_settings("OD", base, str(dd), "B", 28, 4.0, ol)["lora"] == str(dd)
        assert look_settings("OR", base, str(rr), "B", 28, 4.0, ol)["e1r"] == {"adapter": "a"}
        for arm, lo, rep_, st in (("OB", str(bb), "B", 28), ("OD", str(bb), "B", 28), ("OD", str(rr), "B", 28),
                                  ("OR", str(dd), "B", 28), ("OR", str(rr), "other", 28), ("OB", "", "B", 4)):
            try:
                look_settings(arm, base, lo, rep_, st, 4.0, ol)
            except SystemExit:
                continue
            raise AssertionError((arm, lo, rep_, st))
        try:
            look_settings("OB", base, "", "B", 28, 4.0, None)
            raise AssertionError("no OL record accepted")
        except SystemExit:
            pass
    assert set(LOOK_ARMS) <= set(ORACLE_ARMS) and not set(LOOK_ARMS) & set(LORA_ARMS)
    assert all(not set(LOOK_ARMS) & set(v) for v in SITTING_ARMS.values())
    # reading table
    er = {"P": 20, "O": 22, "klein": 10, "qwen": 12}
    assert reading(er, 12, 2, 10, 2, 13, 1, 11, 1, 10)[0].startswith("PASS")
    assert reading(er | {"O": 14}, 12, 2, 10, 2, 13, 1, 11, 1, 10)[0].startswith("image side")
    assert reading(er, 5, 2, 10, 2, 13, 1, 11, 1, 10)[0].startswith("LLM planning")
    assert reading(er, 5, 2, 4, 2, 5, 3, 11, 1, 10)[0].startswith("FAIL")
    assert "strict" in reading(er, 12, 2, 10, 2, 13, 1, 11, 1, 7)[1][0]
    assert "costs 6" in reading(er | {"P": 16}, 12, 2, 10, 2, 13, 1, 11, 1, 10)[1][0]
    assert reading_lora(10, 2, (12, 2), (10, 2), True).startswith("the LoRA helps")
    assert reading_lora(5, 2, (12, 2), (10, 2), True) == "no LoRA claim (PL does not beat P)"
    assert "in-domain LoRA" in reading_lora(5, 2, (12, 2), (10, 2), False)
    assert "in-domain" not in reading_lora(5, 2, (12, 2), (3, 2), False)
    assert reading_ol(8, 1, 25, 18, 9, 27, 21)[0].startswith("the plan costs 7")
    assert reading_ol(3, 2, 22, 21, 9, 27, 21)[0].startswith("the plan costs little")
    assert reading_ol(6, 2, 25, 21, 9, 27, 21)[0].startswith("inconclusive")
    assert reading_ol(3, 2, 22, 21, 7, 27, 21)[1][0].startswith("judging strict")
    assert "unstable" in reading_ol(3, 2, 22, 21, 9, 20, 21)[1][0]
    assert "unstable" in reading_ol(3, 2, 22, 16, 9, 27, 21)[1][0]
    assert sitting_dir(1).name == "blind" and sitting_dir(2).name == "blind2" and sitting_dir(3).name == "blind3"
    # E3q reading table
    rq = lambda rb, eb, br, t=9, f=17: reading_q(rb, eb, br, t, f)     # noqa: E731
    assert rq({"Q": (8, 1), "Q2": (2, 2)}, {"Q": (2, 2), "Q2": (1, 1)}, {"Q": 0, "Q2": 1})[0].startswith("PASS (Q)")
    assert rq({"Q": (2, 1), "Q2": (9, 0)}, {"Q": (2, 2), "Q2": (1, 1)}, {"Q": 0, "Q2": 1})[0].startswith("PASS (Q2)")
    assert rq({"Q": (3, 1), "Q2": (4, 2)}, {"Q": (2, 2), "Q2": (1, 1)}, {"Q": 0, "Q2": 0})[0].startswith("KILL")
    assert rq({"Q": (9, 0), "Q2": (2, 2)}, {"Q": (8, 1), "Q2": (1, 1)}, {"Q": 0, "Q2": 0})[0].startswith("inconclusive")
    assert rq({"Q": (9, 0), "Q2": (2, 2)}, {"Q": (2, 2), "Q2": (1, 1)}, {"Q": 6, "Q2": 0})[1]["Q"] == "broken"
    assert rq({"Q": (9, 0)}, {"Q": (2, 2)}, {"Q": 0})[0].startswith("PASS (Q)")          # Q2 dropped
    assert rq({"Q": (3, 1)}, {"Q": (2, 2)}, {"Q": 0})[0].startswith("inconclusive: Q shows no drop")   # no KILL without Q2
    # amendment 1: a painted arm that becomes a mangled one (residue -> anatomy, paint still there) is not a drop
    import tempfile  # noqa: PLC0415
    global OUT
    keep_out = OUT
    with tempfile.TemporaryDirectory() as td:
        OUT = Path(td)
        d3 = sitting_dir(3)
        d3.mkdir(parents=True)
        key, led = [], []
        for i in range(30):
            for arm, v in (("F", "residue"), ("Q", "anatomy")):
                pid = f"s3_{len(key):04d}"
                key.append({"panel": pid, "id": f"e3_{i:03d}", "arm": arm})
                led.append({"panel": pid, "verdict": v, "limb": "moved", "paint": True})
        (d3 / "key.json").write_text(json.dumps(key))
        (d3 / "ledger.json").write_text(json.dumps(led))
        r3 = load_sitting(3)
        assert sum(r3[(f"e3_{i:03d}", "Q")][2] for i in range(30)) == 30      # paint counted although verdict anatomy
        led[0].pop("paint")
        (d3 / "ledger.json").write_text(json.dumps(led))
        try:
            load_sitting(3)
            raise AssertionError("sitting 3 must refuse a panel without a paint call")
        except SystemExit:
            pass
    OUT = keep_out
    assert "little room" in rq({"Q": (3, 1)}, {"Q": (2, 2)}, {"Q": 0}, f=8)[2][0]
    assert ATTN_MODE == {"F": "open", "Q": "cut", "Q2": "iso", "QT": "isotext", "QE": "refs", "N": "notext",
                         "SX": "srcout", "MX": "mapout"}
    assert not set(E3O_ARMS) & {STOCK_RERUN, "O", "Os"} and set(E3O_ARMS) <= set(ORACLE_ARMS)
    assert set(ARMS3 + ARMS4 + ARMS5) <= set(ORACLE_ARMS) and set(ARMS3 + ARMS4 + ARMS5) <= set(GEN_ARMS)
    import e3q_attn  # noqa: PLC0415
    assert set(ATTN_MODE.values()) == set(e3q_attn.MODES) - {"mapiso"}   # mapiso: E1d training only
    # E3q2 reading table: broken > less paint > more paint > no change
    r2 = lambda rb, eb, br, t=9, f=17, ag=27: reading_q2(rb, eb, br, t, f, ag)     # noqa: E731
    z = {"QT": (2, 2), "QE": (2, 2)}
    assert r2({"QT": (8, 1), "QE": (2, 2)}, z, {"QT": 0, "QE": 0})[0].startswith("PASS (QT)")
    assert r2({"QT": (2, 2), "QE": (8, 0)}, z, {"QT": 0, "QE": 0})[0].startswith("PASS (QE)")
    k = r2({"QT": (2, 2), "QE": (0, 9)}, z, {"QT": 0, "QE": 0})
    assert k[0].startswith("KILL") and k[1] == {"QT": "no change", "QE": "more paint"}
    assert any("outside cut" in n for n in k[2])
    k = r2({"QT": (9, 0), "QE": (2, 2)}, {"QT": (7, 0), "QE": (2, 2)}, {"QT": 0, "QE": 6})
    assert k[0].startswith("VOID") and k[1] == {"QT": "broken", "QE": "broken"}
    assert r2({"QT": (3, 1), "QE": (2, 2)}, z, {"QT": 0, "QE": 0})[0].startswith("KILL")
    assert "unstable" in r2({"QT": (3, 1)}, {"QT": (2, 2)}, {"QT": 0}, ag=20)[2][0]
    # E3q-n: ruled on the new cases alone; pooled is a note; break threshold scales with n (12 at 60)
    assert reading_qn((8, 0), (2, 3), 0, 9, 60)[0].startswith("PASS")
    assert reading_qn((5, 2), (2, 3), 0, 9, 60, pooled=(9, 2))[0].startswith("KILL")   # pooled would pass: ignored
    assert reading_qn((8, 0), (2, 3), 12, 9, 60)[0].startswith("inconclusive")
    assert reading_qn((8, 0), (2, 3), 11, 9, 60)[0].startswith("PASS")
    assert reading_qn((8, 0), (9, 1), 0, 9, 60)[0].startswith("inconclusive")
    sf = {"repo": "k", "steps": 4, "diffusers": "0.40.0", "torch": "2.9"}
    log = [{"arm": "F", "settings": dict(sf, attn={"mode": "open"})}]
    check_vs_f("QT", dict(sf), log)
    check_vs_f("Q", dict(sf, diffusers="0.43.0"), log)            # only QT / QE are judged against stored F
    for bad in (dict(sf, diffusers="0.43.0"), dict(sf, steps=8)):
        try:
            check_vs_f("QE", bad, log)
            raise AssertionError("QE must refuse settings or versions that differ from F's")
        except SystemExit:
            pass
    assert "no third look" in reading_qn((8, 0), (9, 1), 0, 9, 60)[0]
    # E3t: checked against the F records of the cases being generated (sitting 5's F on cases_n), not the first F
    log = [{"arm": "F", "id": "e3_002", "settings": dict(sf, attn={"mode": "open"})},
           {"arm": "F", "id": "e3_060", "settings": dict(sf, diffusers="0.43.0", attn={"mode": "open"})},
           {"arm": "F", "id": "e3_061", "settings": dict(sf, diffusers="0.43.0", attn={"mode": "open"})}]
    check_vs_f("N", dict(sf, diffusers="0.43.0"), log, ids={"e3_060", "e3_061"})
    check_vs_f("Q2", dict(sf, diffusers="0.43.0"), log, ids={"e3_060"})
    for bad_s, bad_ids in ((dict(sf), {"e3_060"}), (dict(sf, diffusers="0.43.0"), {"e3_002", "e3_060"}),
                           (dict(sf, diffusers="0.43.0"), {"e3_099"})):
        try:
            check_vs_f("N", bad_s, log, ids=bad_ids)
            raise AssertionError(f"E3t check must refuse {bad_ids}")
        except SystemExit:
            pass
    assert "raises paint" in reading_qn((0, 8), (2, 3), 0, 9, 60)[1][0]
    print("SELF-TEST OK")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--dump-prompts", metavar="DIR")
    ap.add_argument("--import-answers", metavar="FILE")
    ap.add_argument("--plan-report", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--panels", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--review-page", action="store_true")
    ap.add_argument("--arm", choices=GEN_ARMS)
    ap.add_argument("--sitting", type=int, choices=tuple(SITTING_ARMS), default=1)
    ap.add_argument("--cases", default="cases.json", help="case list in runs/e3 (E3q-n: cases_n.json)")
    ap.add_argument("--reproduce", action="store_true", help="E3q: stored O vs stock re-run Os vs F (reported)")
    ap.add_argument("--tag")
    ap.add_argument("--graph", action="store_true", help="E3g: the full part graph as the planner's input")
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--qwen-repo", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--qwen-mode", choices=("nf4", "sequential", "full"), default="nf4")
    ap.add_argument("--qwen-nf4-dir", default="")
    ap.add_argument("--lora", default="", help="arms PL / OL: the final E1b LoRA dir; OD: E1d; OR: E1r")
    ap.add_argument("--repo-base", default=BASE_REPO, help="arms PL / OL base model (look arms: OL's logged one)")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.freeze:
        return cmd_freeze(a)
    if a.dump_prompts:
        return cmd_dump(a)
    if a.import_answers:
        if not a.tag:
            raise SystemExit("--tag is required")
        return cmd_import(a)
    if a.plan_report:
        return cmd_plan_report(a)
    if a.generate:
        if not a.arm:
            raise SystemExit("--arm is required")
        return cmd_generate(a)
    if a.panels:
        return cmd_panels(a)
    if a.score:
        return cmd_score(a)
    if a.review_page:
        return cmd_review_page(a)
    if a.reproduce:
        return cmd_reproduce(a)
    ap.print_help()


if __name__ == "__main__":
    main()
