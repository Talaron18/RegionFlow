"""E4j: can an LLM / VLM move joints? (NEXT_STAGE.md §8; rule in MODERN_BASE_EVAL.md "E4j".)

Renders, not real images: the skeleton comes from the renderer (standing in for the reversed
detail flow + attribution graph), so no pose estimator is used. The model gets the scene's
joints (every person, in the TARGET person's body frame) and a natural instruction that names
the person and the arm (no target pose). It answers with the new elbow and wrist of the arm it
moves. A fixed step then keeps the bone lengths: elbow' = shoulder + L1 * unit(elbow - shoulder),
wrist' = elbow' + L2 * unit(wrist - elbow). Scored automatically against the rendered "after"
joints.

    python bench/e4j_editor.py --self-test                     # CPU, numpy only
    # scenes (bpy + MPFB2; see bench/e4j_gen.py):
    python bench/e4j_gen.py --out runs/e4j/scenes --n 40
    python bench/e4j_editor.py --check-scenes                  # task counts, IK check, baselines
    python bench/e4j_editor.py --contact                       # before / after sheet with skeletons
    python bench/e4j_editor.py --probe                         # sensible hand-written answers, scored
    # answerers (same four as E4), each with its own --tag:
    python bench/e4j_editor.py --run --tag qwen25_7b --model Qwen/Qwen2.5-VL-7B-Instruct   # text only
    python bench/e4j_editor.py --run --tag qwen25_7b_vlm --model Qwen/Qwen2.5-VL-7B-Instruct --image
    python bench/e4j_editor.py --run --tag qwen_27b --backend openai --base-url http://localhost:8080/v1 \
        --model qwen38-27b-official
    python bench/e4j_editor.py --run --tag deepseek --backend openai --base-url https://api.deepseek.com \
        --model deepseek-chat                                  # key: env E4_API_KEY
    python bench/e4j_editor.py --dump-prompts DIR [--image]    # for Sonnet (subagent, prompt only)
    python bench/e4j_editor.py --import-answers FILE --tag sonnet --model sonnet
    python bench/e4j_editor.py --score [--tag T ...]           # all tags found if none given
    # revision r1 (Qwen3.8-27B only; MODERN_BASE_EVAL "E4j revision r1"): wrist target + elbow word, IK
    python bench/e4j_editor.py --run --format ik --tag qwen_27b_ik --backend openai \
        --base-url http://localhost:8080/v1 --model qwen38-27b-official             # server: --reasoning off
    python bench/e4j_editor.py --run --format ik --tag qwen_27b_ik_think --backend openai \
        --base-url http://localhost:8080/v1 --model qwen38-27b-official \
        --max-new 8192 --sampling qwen-thinking                                       # server: reasoning on

Body frame of the target person: origin = the point on the floor under the person (rig
origin), x = the person's own left, y = the person's forward, z = up; metres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "e4j"
SCENES = OUT / "scenes"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1b_gen import POSE_WORDS, POSES, TARGET_POSES  # noqa: E402  (no bpy at import)

# ---------------------------------------------------------------- pre-registered constants
N_SCENES = 40
WRIST_TOL = 0.25          # wrist error / arm length (L1 + L2), after the bone-length step
ELBOW_TOL = 0.30          # elbow error / arm length
JITTER = 0.10             # canonical "after" poses: the generator's jitter (= E1b)
# 40 scenes: 10 canonical (parity check) + 30 whose goal a pose table cannot produce
SCHEDULE = (["canonical"] * 10 + ["hip"] * 4 + ["head"] * 4 + ["across"] * 4 + ["reach"] * 5
            + ["point_person"] * 5 + ["point_object"] * 4 + ["side_out"] * 4)
NON_CANON = ("hip", "head", "across", "reach", "point_person", "point_object", "side_out")
PASS_NONCANON = 18        # of 30
# canonical scenes: descriptive only (amendment before any answer, 2026-12-08): the E1b pose
# words do not pin the E1b poses ("raised straight up" read literally misses by 0.31 L)
BEAT_BC = 4               # b - c >= 4 and exact two-sided McNemar p <= 0.05 (as E1b)
BEAT_P = 0.05
REST_POSES = ("down", "down", "side_low", "chest")
PROMPT_JOINTS = ("shoulder_L", "elbow_L", "wrist_L", "hand_end_L", "shoulder_R", "elbow_R",
                 "wrist_R", "hand_end_R", "hip_L", "hip_R", "pelvis", "neck", "head", "head_top")
MAX_NEW = 600
MAX_NEW_RUN = [MAX_NEW]


def schedule(seed):
    s = list(SCHEDULE)
    random.Random(seed).shuffle(s)
    assert len(s) == N_SCENES
    return s


# ---------------------------------------------------------------- geometry (numpy)
def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("zero vector")
    return v / n


def world_to_body(p, origin, yaw):
    """World point -> body frame (x their left, y their forward, z up). MPFB humans face -y at
    yaw 0 with their left at +x (rig local); the rig is turned by `yaw` about z."""
    d = np.asarray(p, float) - np.asarray(origin, float)
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    return np.array([lx, -ly, d[2]])


def body_to_world(b, origin, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = b[0], -b[1]
    return np.array([c * lx - s * ly + origin[0], s * lx + c * ly + origin[1], b[2] + origin[2]])


def canon_dirs(pose, side, rng=None, jitter=0.0):
    """Body-frame upper-arm / forearm directions of an E1b canonical pose (POSES are written
    for the LEFT arm with world -y = the person's forward at yaw 0)."""
    sx = 1 if side == "L" else -1
    out = []
    for v in POSES[pose]:
        b = [v[0] * sx, -v[1], v[2]]
        if rng is not None and jitter:
            b = [c + rng.uniform(-jitter, jitter) for c in b]
        out.append(unit(b))
    return out


def chain(S, u, f, L1, L2):
    E = np.asarray(S, float) + L1 * unit(u)
    return E, E + L2 * unit(f)


def ik_two_bone(S, G, L1, L2, pole):
    """Elbow / wrist for a wrist goal G with fixed lengths; the elbow bends toward `pole`.
    Out-of-reach goals are clamped along the shoulder->goal line. Returns (E, W, clamped)."""
    S, G = np.asarray(S, float), np.asarray(G, float)
    n = unit(G - S)
    d0 = float(np.linalg.norm(G - S))
    d = min(max(d0, abs(L1 - L2) + 1e-3), (L1 + L2) * 0.999)
    a = math.acos(max(-1.0, min(1.0, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d))))
    p = np.asarray(pole, float)
    p = p - n * n.dot(p)
    p = unit(p) if np.linalg.norm(p) > 1e-6 else unit(np.cross(n, [0, 0, 1]))
    E = S + L1 * (math.cos(a) * n + math.sin(a) * p)
    W = E + L2 * unit(S + d * n - E)
    return E, W, abs(d - d0) > 1e-6


def fix_lengths(S, E_m, W_m, L1, L2):
    """The fixed step: keep the model's directions, restore the bone lengths."""
    E = np.asarray(S, float) + L1 * unit(np.asarray(E_m, float) - np.asarray(S, float))
    return E, E + L2 * unit(np.asarray(W_m, float) - np.asarray(E_m, float))


def elbow_angle(S, E, W):
    a, b = unit(np.asarray(S) - E), unit(np.asarray(W) - E)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a.dot(b))))))


# ---------------------------------------------------------------- tasks
SIDE_WORD = {"L": "left", "R": "right"}


def task_goal(task, side, T, others, obj, rng):
    """Truth for one task in the target's body frame.
    T: target joints (body frame, dict name -> xyz); others: {pid: joints}; obj: {"position"}.
    Returns (spec, E, W) with spec = {"type", "detail", "ref" ...}; the generator poses the rig
    along S->E, E->W, so the rendered joints are the truth that is scored."""
    S = np.asarray(T[f"shoulder_{side}"])
    L1 = float(np.linalg.norm(np.subtract(T[f"elbow_{side}"], S)))
    L2 = float(np.linalg.norm(np.subtract(T[f"wrist_{side}"], T[f"elbow_{side}"])))
    sx = 1 if side == "L" else -1
    other = "R" if side == "L" else "L"
    spec = {"type": task}
    if task == "canonical":
        pose = rng.choice(TARGET_POSES)
        u, f = canon_dirs(pose, side, rng, JITTER)
        E, W = chain(S, u, f, L1, L2)
        spec["pose"] = pose
        return spec, E, W
    if task in ("point_person", "point_object", "side_out"):
        if task == "point_person":
            q = spec["ref"] = nearest_person(T, others)
            d = unit(np.asarray(others[q]["head"]) - S)
        elif task == "point_object":
            d = unit(np.asarray(obj["position"]) - S)
        else:
            d = np.array([sx, 0.0, 0.0])
        E, W = chain(S, d, d, L1, L2)
        return spec, E, W
    if task == "hip":
        G, pole = np.asarray(T[f"hip_{side}"]) + [sx * 0.13, 0.0, 0.10], [sx, -0.7, 0.0]
    elif task == "head":
        G, pole = np.asarray(T["head_top"]) + [sx * 0.10, 0.0, -0.02], [sx, 0.0, 0.5]
    elif task == "across":
        G, pole = np.asarray(T[f"shoulder_{other}"]) + [0.0, 0.10, -0.03], [sx * 0.3, 0.3, -1.0]
    elif task == "reach":
        q = spec["ref"] = nearest_person(T, others)
        Q = others[q]
        sh = min(("shoulder_L", "shoulder_R"), key=lambda k: np.linalg.norm(np.subtract(Q[k], S)))
        spec["ref_joint"] = sh
        G, pole = np.asarray(Q[sh]) + [0.0, 0.0, 0.05], [sx * 0.3, 0.0, -1.0]
    else:
        raise ValueError(task)
    E, W, clamped = ik_two_bone(S, G, L1, L2, pole)
    spec["goal"] = [round(float(v), 4) for v in G]
    spec["clamped"] = bool(clamped)
    return spec, E, W


def nearest_person(T, others):
    c = np.asarray(T["neck"])
    return min(sorted(others), key=lambda q: np.linalg.norm(np.subtract(others[q]["neck"], c)))


def reach_ok(T, others, side):
    """`reach` is used only when the nearest person's nearer shoulder is within 0.97 arm."""
    S = np.asarray(T[f"shoulder_{side}"])
    L = np.linalg.norm(np.subtract(T[f"elbow_{side}"], S)) + \
        np.linalg.norm(np.subtract(T[f"wrist_{side}"], T[f"elbow_{side}"]))
    if not others:
        return False
    Q = others[nearest_person(T, others)]
    d = min(np.linalg.norm(np.subtract(Q[k], S) + [0, 0, 0.05]) for k in ("shoulder_L", "shoulder_R"))
    return bool(d <= 0.97 * L)


def instruction(spec, p, side, obj=None):
    sw, ow = SIDE_WORD[side], SIDE_WORD["R" if side == "L" else "L"]
    t = spec["type"]
    if t == "canonical":
        return f"{p} moves their {sw} arm so that it is {POSE_WORDS[spec['pose']]}."
    if t == "hip":
        return f"{p} puts their {sw} hand on their {sw} hip."
    if t == "head":
        return f"{p} puts their {sw} hand on top of their head."
    if t == "across":
        return f"{p} puts their {sw} hand on their {ow} shoulder."
    if t == "reach":
        return f"{p} rests their {sw} hand on {spec['ref']}'s shoulder."
    if t == "point_person":
        return f"{p} points at {spec['ref']} with their {sw} arm held straight."
    if t == "point_object":
        return f"{p} points at the {obj['colour']} {obj['kind']} on the floor with their {sw} arm held straight."
    if t == "side_out":
        return f"{p} holds their {sw} arm straight out to the side at shoulder height."
    raise ValueError(t)


# ---------------------------------------------------------------- scenes (written by e4j_gen.py)
def load_scenes(d=None):
    d = Path(d or SCENES)
    man = d / "manifest.jsonl"
    if not man.exists():
        raise SystemExit(f"no {man}: generate the scenes first (bench/e4j_gen.py)")
    recs = [json.loads(ln) for ln in man.read_text().splitlines() if ln.strip()]
    out = []
    for r in recs:
        if not r.get("ok"):
            continue
        out.append(json.loads((d / r["id"] / "scene.json").read_text()) | {"_dir": str(d / r["id"])})
    return out


def body_joints(scene, state):
    """{pid: {joint: xyz}} for every person, in the target's body frame."""
    t = scene["persons"][scene["target"]]
    o, yaw = t["origin"], t["yaw"]
    return {pid: {k: world_to_body(v, o, yaw) for k, v in p[f"joints_{state}"].items()}
            for pid, p in scene["persons"].items()}


def body_objects(scene):
    t = scene["persons"][scene["target"]]
    return [o | {"position": world_to_body(o["position"], t["origin"], t["yaw"])}
            for o in scene["objects"]]


def truth(scene):
    a = body_joints(scene, "after")[scene["target"]]
    s = scene["arm"]
    return np.asarray(a[f"shoulder_{s}"]), np.asarray(a[f"elbow_{s}"]), np.asarray(a[f"wrist_{s}"])


def lengths(scene):
    bl = scene["persons"][scene["target"]]["bone_lengths_before"]
    s = scene["arm"]
    return bl[f"upper_arm_{s}"], bl[f"forearm_{s}"]


# ---------------------------------------------------------------- prompt
SYSTEM = ("You edit a 3D scene of people given as joint positions. You never change anything except "
          "what the instruction asks. Answer with one fenced JSON block and nothing important outside it.")

USER_TMPL = """Scene (JSON). Persons are p1..pN. Every coordinate is in metres in {t}'s body frame: \
origin on the floor under {t}, x = {t}'s own left, y = {t}'s forward, z = up. \
L / R in joint names are from each person's own point of view. \
`bone_lengths` are {t}'s arm bones; they do not change.{image_note}

{scene}

Instruction: {instruction}

Move one arm of {t} to do this. Only the elbow and wrist of that arm move; the shoulder stays where it \
is, and a fixed step afterwards restores the bone lengths along the directions you give. \
Reply with one block exactly like this (example format only, not the answer):
```json
{{"arm": "{t}.arm_L", "elbow": [0.25, 0.05, 1.20], "wrist": [0.30, 0.10, 0.95]}}
```
`arm` is {t}.arm_L or {t}.arm_R; `elbow` and `wrist` are the new positions in the frame above."""

# revision r1 (pre-registered 2026-12-08, for Qwen3.8-27B): the model names the wrist's target
# point and the elbow's bend; two-bone IK (fixed lengths, true shoulder) places the arm. A target
# out of reach gives a straight arm toward it.
IK_TAIL = """Move one arm of {t} to do this. Give the point the wrist should go to (`target`, in the frame above) and which way the elbow should bend (`elbow`: one of down, out, back, forward, up; "out" = away from the body on that arm's side). An inverse-kinematics step then places the arm: the shoulder stays where it is and the bone lengths do not change; if the target is out of reach, the arm is held straight toward it. Reply with one block exactly like this (example format only, not the answer):
```json
{{"arm": "{t}.arm_L", "target": [0.30, 0.10, 0.95], "elbow": "down"}}
```
`arm` is {t}.arm_L or {t}.arm_R."""
ELBOW_WORDS = ("down", "out", "back", "forward", "up")
FORMAT = ["joints"]        # "joints" (the pre-registered E4j format) or "ik" (revision r1)


def elbow_pole(word, side):
    sx = 1 if side == "L" else -1
    return {"down": [0, 0, -1], "out": [sx, 0, 0], "back": [0, -1, 0], "forward": [0, 1, 0],
            "up": [0, 0, 1]}[word]


IMAGE_NOTE = (" The attached image is the scene before the edit, with each person's id written at "
              "their head.")


def prompt_scene(scene):
    j = body_joints(scene, "before")
    r = lambda v: [round(float(x), 2) for x in v]  # noqa: E731
    persons = []
    for pid in sorted(j):
        p = {"id": pid, "joints": {k: r(j[pid][k]) for k in PROMPT_JOINTS if k in j[pid]}}
        if pid == scene["target"]:
            p["bone_lengths"] = {k: round(v, 3) for k, v in
                                 scene["persons"][pid]["bone_lengths_before"].items()}
        persons.append(p)
    objs = [{"id": o["id"], "kind": o["kind"], "colour": o["colour"], "position": r(o["position"])}
            for o in body_objects(scene)]
    return {"persons": persons, "objects": objs}


def make_prompt(scene, image=False, fmt=None):
    text = USER_TMPL.format(t=scene["target"], instruction=scene["instruction"],
                            scene=json.dumps(prompt_scene(scene), separators=(",", ":")),
                            image_note=IMAGE_NOTE if image else "")
    if (fmt or FORMAT[0]) == "ik":
        head = text[:text.index("Move one arm of")]
        text = head + IK_TAIL.format(t=scene["target"])
    return text


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- parse
FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)


def parse_answer(text, target):
    """Strict: exactly one fenced JSON object with arm, elbow, wrist (3 finite numbers each)."""
    m = FENCE.findall(strip_think(text))
    if len(m) != 1:
        return None, f"{len(m)} fenced JSON blocks"
    try:
        d = json.loads(m[0])
    except json.JSONDecodeError as e:
        return None, f"json: {e}"
    if not isinstance(d, dict) or set(d) != {"arm", "elbow", "wrist"}:
        return None, f"keys {sorted(d) if isinstance(d, dict) else type(d).__name__}"
    am = re.fullmatch(r"(p\d+)\.arm_([LR])", str(d["arm"]).strip())
    if not am:
        return None, f"arm {d['arm']!r}"
    pts = {}
    for k in ("elbow", "wrist"):
        v = d[k]
        if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float))
                                                              and not isinstance(x, bool)
                                                              and math.isfinite(x) for x in v)):
            return None, f"{k} {v!r}"
        pts[k] = [float(x) for x in v]
    return {"person": am.group(1), "side": am.group(2), **pts}, None


def parse_answer_ik(text, target):
    """Revision r1: exactly one fenced JSON object with arm, target (3 finite numbers), elbow (word)."""
    m = FENCE.findall(strip_think(text))
    if len(m) != 1:
        return None, f"{len(m)} fenced JSON blocks"
    try:
        d = json.loads(m[0])
    except json.JSONDecodeError as e:
        return None, f"json: {e}"
    if not isinstance(d, dict) or set(d) != {"arm", "target", "elbow"}:
        return None, f"keys {sorted(d) if isinstance(d, dict) else type(d).__name__}"
    am = re.fullmatch(r"(p\d+)\.arm_([LR])", str(d["arm"]).strip())
    if not am:
        return None, f"arm {d['arm']!r}"
    v = d["target"]
    if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                          and math.isfinite(x) for x in v)):
        return None, f"target {v!r}"
    if d["elbow"] not in ELBOW_WORDS:
        return None, f"elbow {d['elbow']!r}"
    return {"person": am.group(1), "side": am.group(2), "target": [float(x) for x in v],
            "elbow_bend": d["elbow"]}, None


def arm_from_parsed(scene, p):
    """(elbow, wrist) in the body frame from either answer format."""
    if "target" not in p:
        return p["elbow"], p["wrist"]
    S, _, _ = truth(scene)
    L1, L2 = lengths(scene)
    E, W, _ = ik_two_bone(S, p["target"], L1, L2, elbow_pole(p["elbow_bend"], p["side"]))
    return E, W


# ---------------------------------------------------------------- scoring
def score_pred(scene, person, side, E_m, W_m):
    """Errors of a predicted arm vs the rendered 'after' arm. A wrong arm (wrong person or side)
    fails; its errors are measured on the true arm, which then stays where it was."""
    S, E_t, W_t = truth(scene)
    L1, L2 = lengths(scene)
    arm_ok = person == scene["target"] and side == scene["arm"]
    if arm_ok:
        E, W = fix_lengths(S, E_m, W_m, L1, L2)
    else:
        b = body_joints(scene, "before")[scene["target"]]
        E, W = np.asarray(b[f"elbow_{scene['arm']}"]), np.asarray(b[f"wrist_{scene['arm']}"])
    L = L1 + L2
    we, ee = float(np.linalg.norm(W - W_t) / L), float(np.linalg.norm(E - E_t) / L)
    return {"arm_ok": bool(arm_ok), "wrist_err": round(we, 4), "elbow_err": round(ee, 4),
            "elbow_angle_err": round(abs(elbow_angle(S, E, W) - elbow_angle(S, E_t, W_t)), 1),
            "pass": bool(arm_ok and we <= WRIST_TOL and ee <= ELBOW_TOL)}


def baseline_canon(scene, pose):
    S, _, _ = truth(scene)
    L1, L2 = lengths(scene)
    u, f = canon_dirs(pose, scene["arm"])
    E, W = chain(S, u, f, L1, L2)
    return score_pred(scene, scene["target"], scene["arm"], E, W)


ALL_POSES = tuple(POSES)    # down + the 5 target poses


def baseline_table(scenes):
    """Keyword -> canonical pose. Canonical instructions use their own pose word (exact).
    Other instruction types: the ONE canonical pose (of the 6) with the lowest median wrist
    error over that type's scenes, chosen with the truth: the best any fixed keyword table could
    do, so the test against it is conservative."""
    table = {}
    for t in NON_CANON:
        sc = [s for s in scenes if s["task"]["type"] == t]
        if sc:
            table[t] = min(ALL_POSES, key=lambda p: (float(np.median(
                [baseline_canon(s, p)["wrist_err"] for s in sc])), p))
    return table


def baseline_scores(scenes):
    table = baseline_table(scenes)
    out = {}
    for s in scenes:
        t = s["task"]["type"]
        pose = s["task"]["pose"] if t == "canonical" else table[t]
        out[s["id"]] = baseline_canon(s, pose) | {"pose": pose}
    oracle = {s["id"]: min((baseline_canon(s, p) | {"pose": p} for p in ALL_POSES),
                           key=lambda r: r["wrist_err"]) for s in scenes}
    still = {}
    for s in scenes:
        b = body_joints(s, "before")[s["target"]]
        still[s["id"]] = score_pred(s, s["target"], s["arm"], b[f"elbow_{s['arm']}"],
                                    b[f"wrist_{s['arm']}"])
    return table, out, oracle, still


def mcnemar_p(b, c):
    """Exact two-sided McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def reading(n_nc, b, c):
    """On the 30 non-canonical scenes only (canonical: descriptive)."""
    p = mcnemar_p(b, c)
    beats = (b - c) >= BEAT_BC and p <= BEAT_P
    if beats and n_nc >= PASS_NONCANON:
        return "passes", p
    if beats:
        return "partial", p
    return "fails", p


# ---------------------------------------------------------------- answerers
def answers_path(tag):
    return OUT / f"answers_{tag}.jsonl"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def latest(path):
    d = {}
    for r in read_jsonl(path):
        d[r["id"]] = r
    return d


def gen_transformers(model_id, image):
    import torch  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415
    if "VL" not in model_id:
        if image:
            raise SystemExit("--image needs a VL model")
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                     device_map="auto")

        def gen(prompt, img_path=None):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=MAX_NEW_RUN[0], do_sample=False)
            return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return gen
    from PIL import Image  # noqa: PLC0415
    from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: PLC0415
    proc = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto")

    def gen(prompt, img_path=None):
        content = ([{"type": "image"}] if img_path else []) + [{"type": "text", "text": prompt}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": content}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs = [Image.open(img_path).convert("RGB")] if img_path else None
        inp = proc(text=[text], images=imgs, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=MAX_NEW_RUN[0], do_sample=False)
        return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return gen


def gen_openai(base_url, model_id, image):
    key = os.environ.get("E4_API_KEY")
    if not key and not re.match(r"https?://(localhost|127\.0\.0\.1|host\.docker\.internal)", base_url):
        raise SystemExit("set E4_API_KEY in the environment (the key is never read from args or logged)")
    url = base_url.rstrip("/") + "/chat/completions"

    def gen(prompt, img_path=None):
        content = prompt
        if img_path:
            import base64  # noqa: PLC0415
            b64 = base64.b64encode(Path(img_path).read_bytes()).decode()
            content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                       {"type": "text", "text": prompt}]
        body = json.dumps({"model": model_id, **SAMPLING[SAMPLING_RUN[0]], "max_tokens": MAX_NEW_RUN[0],
                           "messages": [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": content}]}).encode()
        hd = {"Content-Type": "application/json"}
        if key:
            hd["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=body, headers=hd)
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                ch = json.loads(r.read())["choices"][0]
                msg = ch["message"]
                LAST_META.clear()
                LAST_META.update(finish_reason=ch.get("finish_reason"), sampling=SAMPLING_RUN[0],
                                 max_tokens=MAX_NEW_RUN[0],
                                 reasoning_chars=len(msg.get("reasoning_content") or ""))
                return msg.get("content") or ""
        except urllib.error.HTTPError as e:
            raise SystemExit(f"HTTP {e.code} from {url}: {e.read()[:500].decode(errors='replace')}")
    return gen


LAST_META = {}
# "greedy" is the pre-registered E4j decoding. "qwen-thinking" (revision r1, reasoning-on run only) is the
# Qwen3-family card's thinking-mode setting; their cards warn that greedy decoding loops in thinking mode.
SAMPLING = {"greedy": {"temperature": 0},
            "qwen-thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 0}}
SAMPLING_RUN = ["greedy"]


def record(scene, raw, model, tag, image):
    prompt = make_prompt(scene, image)
    parse = parse_answer_ik if FORMAT[0] == "ik" else parse_answer
    parsed, err = parse(raw, scene["target"])
    return {"id": scene["id"], "model": model, "tag": tag, "image": bool(image), "format": FORMAT[0],
            "prompt_sha": sha(prompt), "raw": raw, "parsed": parsed, "parse_error": err,
            "api_meta": dict(LAST_META)}


def cmd_run(a):
    scenes = load_scenes(a.scenes)
    OUT.mkdir(parents=True, exist_ok=True)
    path = answers_path(a.tag)
    done = {(r["id"], r["prompt_sha"]) for r in read_jsonl(path)}
    gen = None
    for s in scenes[:a.limit or None]:
        prompt = make_prompt(s, a.image)
        if (s["id"], sha(prompt)) in done:
            continue
        if gen is None:
            gen = gen_openai(a.base_url, a.model, a.image) if a.backend == "openai" \
                else gen_transformers(a.model, a.image)
        raw = gen(prompt, str(Path(s["_dir"]) / "before_labelled.png") if a.image else None)
        rec = record(s, raw, a.model, a.tag, a.image)
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{s['id']} parsed={rec['parsed'] is not None} {rec['parse_error'] or ''}", flush=True)
    print(f"answers -> {path}")


def cmd_dump(a):
    d = Path(a.dump_prompts)
    d.mkdir(parents=True, exist_ok=True)
    (d / "SYSTEM.txt").write_text(SYSTEM)
    scenes = load_scenes(a.scenes)
    for s in scenes:
        (d / f"{s['id']}.txt").write_text(make_prompt(s, a.image))
        if a.image:
            (d / f"{s['id']}.png").write_bytes((Path(s["_dir"]) / "before_labelled.png").read_bytes())
    print(f"{len(scenes)} prompts -> {d}")


def cmd_import(a):
    by = {s["id"]: s for s in load_scenes(a.scenes)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = answers_path(a.tag)
    n = 0
    for r in read_jsonl(a.import_answers):
        rec = record(by[r["id"]], r["raw"], a.model, a.tag, a.image)
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        n += 1
    print(f"{n} answers -> {path}")


# ---------------------------------------------------------------- reports
def cmd_check(a):
    scenes = load_scenes(a.scenes)
    from collections import Counter  # noqa: PLC0415
    man = read_jsonl(Path(a.scenes or SCENES) / "manifest.jsonl")
    print(f"{len(scenes)} ok scenes of {len(man)} generated; not ok: "
          f"{[(r['id'], r.get('error') or r.get('checks')) for r in man if not r.get('ok')]}")
    print("tasks:", dict(Counter(s["task"]["type"] for s in scenes)),
          " arms:", dict(Counter(s["arm"] for s in scenes)))
    print("fallbacks:", [(s["id"], s["task"].get("fallback_from")) for s in scenes
                         if s["task"].get("fallback_from")])
    print("IK clamped:", [s["id"] for s in scenes if s["task"].get("clamped")])
    worst = max(s["checks_detail"]["planned_vs_rendered_m"] for s in scenes)
    print(f"planned vs rendered joints, worst: {worst * 100:.2f} cm")
    table, base, oracle, still = baseline_scores(scenes)
    print("baseline table (type -> pose):", table)
    for name, d in (("keyword baseline", base), ("oracle canonical", oracle), ("no move", still)):
        nc = sum(d[s["id"]]["pass"] for s in scenes if s["task"]["type"] != "canonical")
        c = sum(d[s["id"]]["pass"] for s in scenes if s["task"]["type"] == "canonical")
        med = np.median([d[s["id"]]["wrist_err"] for s in scenes if s["task"]["type"] != "canonical"])
        print(f"  {name:<17} non-canonical {nc}/{sum(s['task']['type'] != 'canonical' for s in scenes)}"
              f"  canonical {c}/{sum(s['task']['type'] == 'canonical' for s in scenes)}"
              f"  median wrist err (non-canonical) {med:.3f}")


def cmd_score(a):
    scenes = load_scenes(a.scenes)
    if len(scenes) != N_SCENES:
        print(f"WARNING: {len(scenes)} ok scenes, the rule is written for {N_SCENES}")
    table, base, oracle, still = baseline_scores(scenes)
    tags = a.tag or sorted(p.stem[len("answers_"):] for p in OUT.glob("answers_*.jsonl"))
    rows = []
    for tag in tags:
        ans = latest(answers_path(tag))
        per = {}
        for s in scenes:
            r = ans.get(s["id"])
            if r is None or r["parsed"] is None:
                per[s["id"]] = {"pass": False, "arm_ok": False, "parsed": False,
                                "missing": r is None, "wrist_err": None}
                continue
            p = r["parsed"]
            E, W = arm_from_parsed(s, p)
            per[s["id"]] = score_pred(s, p["person"], p["side"], E, W) | {"parsed": True}
        nc_ids = [s["id"] for s in scenes if s["task"]["type"] != "canonical"]
        c_ids = [s["id"] for s in scenes if s["task"]["type"] == "canonical"]
        n_nc = sum(per[i]["pass"] for i in nc_ids)
        n_c = sum(per[i]["pass"] for i in c_ids)
        b = sum(per[i]["pass"] and not base[i]["pass"] for i in nc_ids)
        c = sum(base[i]["pass"] and not per[i]["pass"] for i in nc_ids)
        rd, p = reading(n_nc, b, c)
        errs = [per[i]["wrist_err"] for i in nc_ids if per[i]["wrist_err"] is not None]
        by_type = {t: f"{sum(per[s['id']]['pass'] for s in scenes if s['task']['type'] == t)}/"
                      f"{sum(s['task']['type'] == t for s in scenes)}" for t in ("canonical",) + NON_CANON}
        rows.append((tag, n_nc, len(nc_ids), n_c, len(c_ids), b, c, p, rd,
                     sum(not per[i]["parsed"] for i in per),
                     sum(per[i]["parsed"] and not per[i]["arm_ok"] for i in per),
                     float(np.median(errs)) if errs else float("nan"), by_type))
        (OUT / f"scores_{tag}.json").write_text(json.dumps(per, indent=1))
    bn = sum(base[s["id"]]["pass"] for s in scenes if s["task"]["type"] != "canonical")
    bc = sum(base[s["id"]]["pass"] for s in scenes if s["task"]["type"] == "canonical")
    print(f"keyword baseline: non-canonical {bn}, canonical {bc}; table {table}")
    print(f"{'tag':<16} {'non-canon':>9} {'canon*':>6} {'b':>3} {'c':>3} {'p':>7}  reading   "
          f"unparsed wrong-arm med-wrist-err  by type")
    for t, nnc, NNC, nc, NC, b, c, p, rd, up, wa, med, bt in rows:
        print(f"{t:<16} {nnc:>4}/{NNC:<4} {nc:>3}/{NC:<2} {b:>3} {c:>3} {p:>7.4f}  {rd:<9} "
              f"{up:>8} {wa:>9} {med:>13.3f}  {bt}")
    print("* canonical: descriptive only (not in the reading)")


def rot_about(v, axis, deg):
    k, t, v = unit(axis), math.radians(deg), np.asarray(v, float)
    return v * math.cos(t) + np.cross(k, v) * math.sin(t) + k * k.dot(v) * (1 - math.cos(t))


def probe_answers(s):
    """Hand-written, reasonable answers per instruction type (habit 1: score sensible answers on
    the metric before trusting it). Returns {name: (elbow, wrist)} in the body frame."""
    t = s["task"]["type"]
    S, E_t, W_t = truth(s)
    L1, L2 = lengths(s)
    side = s["arm"]
    sx = 1 if side == "L" else -1
    T = body_joints(s, "before")[s["target"]]
    straight = lambda d: chain(S, d, d, L1, L2)  # noqa: E731
    ik = lambda G, pole: ik_two_bone(S, G, L1, L2, pole)[:2]  # noqa: E731
    c = {}
    if t == "canonical":
        lit = {"high": straight([0, 0, 1]), "raise": straight([sx, 0, 1]), "forward": straight([0, 1, 0]),
               "side_low": straight([0.2 * sx, 0.3, -1]),
               "chest": chain(S, [0, 0.3, -1], [-0.5 * sx, 1, 0], L1, L2)}
        c[f"literal {s['task']['pose']}"] = lit[s["task"]["pose"]]
    elif t == "head":
        c["wrist at head_top"] = ik(T["head_top"], [sx, 0, 0.5])
        c["wrist at head_top + 5 cm side"] = ik(np.asarray(T["head_top"]) + [sx * 0.05, 0, 0], [sx, 0, 0.5])
    elif t == "across":
        c["wrist at other shoulder"] = ik(T[f"shoulder_{'R' if side == 'L' else 'L'}"], [0, 0.3, -1])
    elif t == "hip":
        c["wrist at hip joint"] = ik(T[f"hip_{side}"], [sx, -0.5, 0])
        c["wrist at hip + 10 cm out"] = ik(np.asarray(T[f"hip_{side}"]) + [sx * 0.10, 0, 0], [sx, -0.5, 0])
    elif t == "reach":
        Q = body_joints(s, "before")[s["task"]["ref"]]
        c["wrist at their shoulder joint"] = ik(Q[s["task"]["ref_joint"]], [sx * 0.3, 0, -1])
    else:
        d = unit(W_t - S)
        for deg in (10, 15):
            c[f"direction off {deg} deg"] = straight(rot_about(d, np.cross(d, [0, 0, 1]), deg))
    if t in ("hip", "head", "across", "reach"):
        for deg in (30, 45, -30, -45):
            c[f"truth, elbow swivel {deg:+d} deg"] = (S + rot_about(E_t - S, W_t - S, deg), W_t)
    return c


def probe_answers_ik(s):
    """Sensible revision-r1 answers: {name: parsed dict} (target + elbow word)."""
    t, side = s["task"]["type"], s["arm"]
    sx = 1 if side == "L" else -1
    T = body_joints(s, "before")[s["target"]]
    S = np.asarray(T[f"shoulder_{side}"])
    ans = lambda tgt, w: {"person": s["target"], "side": side, "target": list(np.asarray(tgt, float)),  # noqa: E731
                          "elbow_bend": w}
    c = {}
    if t == "hip":
        c["target hip joint, out"] = ans(T[f"hip_{side}"], "out")
        c["target hip + 10 cm out, out"] = ans(np.asarray(T[f"hip_{side}"]) + [sx * 0.10, 0, 0], "out")
    elif t == "head":
        c["target head_top, out"] = ans(T["head_top"], "out")
        c["target head_top, up"] = ans(T["head_top"], "up")
    elif t == "across":
        c["target other shoulder, down"] = ans(T[f"shoulder_{'R' if side == 'L' else 'L'}"], "down")
    elif t == "reach":
        Q = body_joints(s, "before")[s["task"]["ref"]]
        for w in ("down", "out"):
            c[f"target their shoulder, {w}"] = ans(Q[s["task"]["ref_joint"]], w)
    elif t == "point_person":
        c["target their head, down"] = ans(body_joints(s, "before")[s["task"]["ref"]]["head"], "down")
    elif t == "point_object":
        c["target the object, down"] = ans(body_objects(s)[0]["position"], "down")
    elif t == "side_out":
        c["target 2 m to that side, down"] = ans(S + [sx * 2, 0, 0], "down")
    else:
        lit = {"high": [0, 0, 2], "raise": [sx * 2, 0, 2], "forward": [0, 2, 0], "side_low": [sx * 0.4, 0.6, -2],
               "chest": [-sx * 0.15, 0.3, -0.15]}
        c[f"literal {s['task']['pose']}"] = ans(S + lit[s["task"]["pose"]], "down")
    return c


def cmd_probe(a):
    from collections import defaultdict  # noqa: PLC0415
    res = defaultdict(list)
    for s in load_scenes(a.scenes):
        if FORMAT[0] == "ik":
            items = {k: arm_from_parsed(s, p) for k, p in probe_answers_ik(s).items()}
        else:
            items = probe_answers(s)
        for k, (E, W) in items.items():
            res[(s["task"]["type"], k)].append(score_pred(s, s["target"], s["arm"], E, W))
    for (t, k), v in sorted(res.items()):
        print(f"{t:<13} {k:<32} pass {sum(r['pass'] for r in v)}/{len(v)}  median wrist "
              f"{np.median([r['wrist_err'] for r in v]):.2f}  elbow {np.median([r['elbow_err'] for r in v]):.2f}")


def cmd_contact(a):
    """Before / after renders with the target arm drawn (before = white, after = green)."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    scenes = load_scenes(a.scenes)
    tiles = []
    for s in scenes:
        t = s["persons"][s["target"]]
        row = []
        for st in ("before", "after"):
            im = Image.open(Path(s["_dir"]) / f"{st}_rgb.png").convert("RGB")
            dr = ImageDraw.Draw(im)
            j2 = t[f"joints_2d_{st}"]
            pts = [tuple(j2[f"{k}_{s['arm']}"]) for k in ("shoulder", "elbow", "wrist", "hand_end")]
            dr.line(pts, fill=(255, 255, 255) if st == "before" else (40, 230, 60), width=4)
            dr.text((6, 6), f"{s['id']} {st}: {s['instruction']}"[:110], fill=(255, 255, 0))
            row.append(im.resize((im.width // 2, im.height // 2)))
        tile = Image.new("RGB", (sum(r.width for r in row), max(r.height for r in row)))
        x = 0
        for r in row:
            tile.paste(r, (x, 0))
            x += r.width
        tiles.append(tile)
    W = max(t.width for t in tiles)
    for i in range(0, len(tiles), 10):
        part = tiles[i:i + 10]
        sheet = Image.new("RGB", (W, sum(t.height for t in part)), (20, 20, 20))
        y = 0
        for t in part:
            sheet.paste(t, (0, y))
            y += t.height
        p = OUT / f"contact_{i // 10}.png"
        sheet.save(p)
        print(p)


# ---------------------------------------------------------------- self-test
def fake_scene(rng, task, sid="e4j_x"):
    """A synthetic scene with plausible joints (no renderer): for the self-test only."""
    persons = {}
    n = rng.randint(2, 4)
    for k in range(n):
        o = [(k - (n - 1) / 2) * rng.uniform(0.55, 0.85), rng.uniform(-0.3, 0.3), 0.0]
        yaw = math.radians(rng.uniform(-30, 30))
        h = rng.uniform(1.55, 1.85) / 1.7
        jb = {"pelvis": [0, 0, 0.95], "neck": [0, 0, 1.48], "head": [0, 0, 1.55], "head_top": [0, 0.02, 1.72],
              "hip_L": [0.09, 0, 0.92], "hip_R": [-0.09, 0, 0.92]}
        for S, sx in (("L", 1), ("R", -1)):
            jb[f"shoulder_{S}"] = [sx * 0.18, -0.02, 1.42]
            u, f = canon_dirs("down", S)
            E, W = chain(np.asarray(jb[f"shoulder_{S}"]), u, f, 0.28, 0.25)
            jb[f"elbow_{S}"], jb[f"wrist_{S}"] = list(E), list(W)
            jb[f"hand_end_{S}"] = list(W + 0.08 * unit(W - E))
        jw = {kk: list(body_to_world(np.asarray(v) * [1, 1, h], o, yaw)) for kk, v in jb.items()}
        persons[f"p{k + 1}"] = {"origin": o, "yaw": yaw, "joints_before": jw}
    tgt = f"p{rng.randint(1, n)}"
    side = rng.choice("LR")
    T = {k: world_to_body(v, persons[tgt]["origin"], persons[tgt]["yaw"])
         for k, v in persons[tgt]["joints_before"].items()}
    others = {q: {k: world_to_body(v, persons[tgt]["origin"], persons[tgt]["yaw"])
                  for k, v in p["joints_before"].items()} for q, p in persons.items() if q != tgt}
    obj_w = [rng.uniform(-1.5, 1.5), -rng.uniform(1.0, 2.0), 0.11]
    obj = {"id": "ball_1", "kind": "ball", "colour": "red", "position": obj_w}
    obj_b = obj | {"position": world_to_body(obj_w, persons[tgt]["origin"], persons[tgt]["yaw"])}
    if task == "reach" and not reach_ok(T, others, side):
        task = "point_person"
    spec, E, W = task_goal(task, side, T, others, obj_b, rng)
    for q, p in persons.items():
        p["joints_after"] = dict(p["joints_before"])
        L1 = float(np.linalg.norm(np.subtract(p["joints_before"]["elbow_L"], p["joints_before"]["shoulder_L"])))
        L2 = float(np.linalg.norm(np.subtract(p["joints_before"]["wrist_L"], p["joints_before"]["elbow_L"])))
        p["bone_lengths_before"] = {"upper_arm_L": L1, "upper_arm_R": L1, "forearm_L": L2, "forearm_R": L2}
    o, yaw = persons[tgt]["origin"], persons[tgt]["yaw"]
    persons[tgt]["joints_after"][f"elbow_{side}"] = list(body_to_world(E, o, yaw))
    persons[tgt]["joints_after"][f"wrist_{side}"] = list(body_to_world(W, o, yaw))
    sc = {"id": sid, "target": tgt, "arm": side, "task": spec, "persons": persons, "objects": [obj]}
    sc["instruction"] = instruction(spec, tgt, side, obj)
    return sc


def self_test():
    rng = random.Random(0)
    # frames round-trip, and the person's left / forward
    for _ in range(50):
        o, yaw = [rng.uniform(-2, 2) for _ in range(3)], rng.uniform(-3, 3)
        b = np.array([rng.uniform(-1, 1) for _ in range(3)])
        assert np.allclose(world_to_body(body_to_world(b, o, yaw), o, yaw), b)
    assert np.allclose(world_to_body([1, 0, 0], [0, 0, 0], 0.0), [1, 0, 0])     # +x = their left
    assert np.allclose(world_to_body([0, -1, 0], [0, 0, 0], 0.0), [0, 1, 0])    # -y = their forward
    # canonical poses in the body frame: forward goes forward, raise goes outward + up
    u, f = canon_dirs("forward", "L")
    assert u[1] > 0.9 and f[1] > 0.9
    u, f = canon_dirs("raise", "R")
    assert u[0] < 0 and f[2] > 0.8
    # IK: lengths kept, goal reached, elbow toward the pole
    for _ in range(200):
        S = np.array([rng.uniform(-1, 1) for _ in range(3)])
        L1, L2 = rng.uniform(0.25, 0.32), rng.uniform(0.22, 0.28)
        G = S + unit([rng.uniform(-1, 1) for _ in range(3)]) * rng.uniform(0.08, 0.5)
        pole = [rng.uniform(-1, 1) for _ in range(3)]
        E, W, cl = ik_two_bone(S, G, L1, L2, pole)
        assert abs(np.linalg.norm(E - S) - L1) < 1e-6 and abs(np.linalg.norm(W - E) - L2) < 1e-6
        if not cl:
            assert np.linalg.norm(W - G) < 1e-6
    E, W, cl = ik_two_bone([0, 0, 0], [0, 0, 2], 0.3, 0.25, [1, 0, 0])
    assert cl and abs(W[2] - 0.5494) < 1e-3
    E, W, _ = ik_two_bone([0, 0, 0], [0, 0, -0.4], 0.3, 0.25, [1, 0, 0])
    assert E[0] > 0
    # fixed step
    E, W = fix_lengths([0, 0, 0], [0, 0, -1], [1, 0, -1], 0.3, 0.25)
    assert np.allclose(E, [0, 0, -0.3]) and np.allclose(W, [0.25, 0, -0.3])
    # parser
    tg = "p2"
    ok = '```json\n{"arm": "p2.arm_L", "elbow": [0.1, 0.2, 1.1], "wrist": [0.2, 0.3, 0.9]}\n```'
    p, e = parse_answer(ok, tg)
    assert p == {"person": "p2", "side": "L", "elbow": [0.1, 0.2, 1.1], "wrist": [0.2, 0.3, 0.9]}, e
    assert parse_answer("<think>x</think>" + ok, tg)[0] is not None
    for bad in ("no block", ok + ok, ok.replace("arm_L", "hand_L"), ok.replace("[0.1, 0.2, 1.1]", "[0.1, 0.2]"),
                ok.replace('"wrist"', '"hand"'), ok.replace("0.1,", "NaN,"), ok.replace("1.1]", "true]")):
        assert parse_answer(bad, tg)[0] is None, bad
    # McNemar
    assert mcnemar_p(0, 0) == 1.0 and abs(mcnemar_p(10, 3) - 0.0923) < 1e-3
    assert abs(mcnemar_p(7, 3) - 0.3438) < 1e-3 and mcnemar_p(12, 0) < 0.001
    assert reading(20, 10, 1)[0] == "passes" and reading(15, 10, 1)[0] == "partial"
    assert reading(25, 5, 2)[0] == "fails" and reading(18, 6, 0)[0] == "passes"
    assert reading(18, 5, 0)[0] == "fails"           # 5-0: p = 0.0625
    # schedule
    s = schedule(20261208)
    assert len(s) == 40 and s.count("canonical") == 10 and set(s) == {"canonical", *NON_CANON}
    # end to end on synthetic scenes: truth passes, wrong arm fails, baselines behave
    scenes = []
    for i, t in enumerate(schedule(1)):
        sc = fake_scene(random.Random(i), t, f"e4j_{i:03d}")
        scenes.append(sc)
        S, E_t, W_t = truth(sc)
        L1, L2 = lengths(sc)
        assert abs(np.linalg.norm(E_t - S) - L1) < 1e-6 and abs(np.linalg.norm(W_t - E_t) - L2) < 1e-6
        r = score_pred(sc, sc["target"], sc["arm"], E_t, W_t)
        assert r["pass"] and r["wrist_err"] < 1e-6, (t, r)
        other = "R" if sc["arm"] == "L" else "L"
        assert not score_pred(sc, sc["target"], other, E_t, W_t)["pass"]
        # 2x longer bones in the answer, same directions: the fixed step restores them
        assert score_pred(sc, sc["target"], sc["arm"], S + 2 * (E_t - S), S + 2 * (E_t - S) + 2 * (W_t - E_t))["pass"]
        pr = make_prompt(sc)
        assert sc["instruction"] in pr and f"{sc['target']}.arm_L" in pr
        assert ("left" if sc["arm"] == "L" else "right") in sc["instruction"]
        js = json.loads(pr.split("\n\n")[1])
        tj = next(p for p in js["persons"] if p["id"] == sc["target"])["joints"]
        assert tj["shoulder_L"][0] > tj["shoulder_R"][0]            # their left is +x
    table, base, oracle, still = baseline_scores(scenes)
    canon = [x for x in scenes if x["task"]["type"] == "canonical"]
    assert sum(base[x["id"]]["pass"] for x in canon) == len(canon)
    nc = [x for x in scenes if x["task"]["type"] != "canonical"]
    print(f"synthetic: keyword baseline passes {sum(base[x['id']]['pass'] for x in nc)}/{len(nc)} non-canonical, "
          f"oracle canonical {sum(oracle[x['id']]['pass'] for x in nc)}/{len(nc)}, "
          f"no move {sum(still[x['id']]['pass'] for x in nc)}/{len(nc)}; table {table}")
    # revision r1 (IK format)
    okik = '```json\n{"arm": "p2.arm_R", "target": [0.1, 0.4, 1.3], "elbow": "out"}\n```'
    p, e = parse_answer_ik(okik, "p2")
    assert p == {"person": "p2", "side": "R", "target": [0.1, 0.4, 1.3], "elbow_bend": "out"}, e
    for bad in (okik.replace('"out"', '"sideways"'), okik.replace("[0.1, 0.4, 1.3]", "[0.1, 0.4]"),
                okik.replace('"elbow"', '"bend"'), ok):
        assert parse_answer_ik(bad, "p2")[0] is None, bad
    for sc in scenes:
        S, E_t, W_t = truth(sc)
        t = sc["task"]["type"]
        if t in ("point_person", "point_object", "side_out"):
            # a target far along the true direction gives the true straight arm, whatever the word
            pr = {"person": sc["target"], "side": sc["arm"], "target": list(S + 5 * (W_t - S)), "elbow_bend": "up"}
            E, W = arm_from_parsed(sc, pr)
            r = score_pred(sc, sc["target"], sc["arm"], E, W)       # 0.999 reach clamp: ~0.001 L, elbow ~0.03 L
            assert r["wrist_err"] < 0.01 and r["elbow_err"] < 0.05, (t, r)
        if np.linalg.norm(W_t - S) < 0.99 * sum(lengths(sc)):
            pr = {"person": sc["target"], "side": sc["arm"], "target": list(W_t), "elbow_bend": "down"}
            E, W = arm_from_parsed(sc, pr)
            assert np.linalg.norm(W - W_t) < 1e-6                  # a reachable target is reached
    old_fmt = FORMAT[0]
    FORMAT[0] = "ik"
    pr = make_prompt(scenes[0])
    FORMAT[0] = old_fmt
    assert '"target"' in pr and "inverse-kinematics" in pr and pr != make_prompt(scenes[0])
    assert make_prompt(scenes[0]).count("fixed step") == 1          # the joints format is unchanged
    print("SELF-TEST OK")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=None, help=f"scene folder (default {SCENES})")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-scenes", action="store_true")
    ap.add_argument("--contact", action="store_true")
    ap.add_argument("--probe", action="store_true", help="score hand-written sensible answers")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--dump-prompts", metavar="DIR")
    ap.add_argument("--import-answers", metavar="FILE")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--tag", nargs="*", default=[], help="one tag for --run / --import-answers; "
                    "any number for --score (all found if none)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--backend", choices=("transformers", "openai"), default="transformers")
    ap.add_argument("--base-url", default="http://localhost:8080/v1")
    ap.add_argument("--format", choices=("joints", "ik"), default="joints",
                    help="ik = revision r1: wrist target + elbow bend word, arm placed by IK")
    ap.add_argument("--image", action="store_true", help="VLM variant: the labelled before render too")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--sampling", choices=tuple(SAMPLING), default="greedy", help="openai backend only")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    MAX_NEW_RUN[0] = a.max_new
    SAMPLING_RUN[0] = a.sampling
    FORMAT[0] = a.format
    if a.self_test:
        return self_test()
    if a.check_scenes:
        return cmd_check(a)
    if a.contact:
        return cmd_contact(a)
    if a.probe:
        return cmd_probe(a)
    if a.dump_prompts:
        return cmd_dump(a)
    if a.score:
        return cmd_score(a)
    if len(a.tag) != 1:
        raise SystemExit("give exactly one --tag")
    a.tag = a.tag[0]
    if a.import_answers:
        return cmd_import(a)
    if a.run:
        return cmd_run(a)
    ap.print_help()


if __name__ == "__main__":
    main()
