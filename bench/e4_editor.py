"""E4 coarse-editor test harness (NEXT_STAGE.md section 5 row E4; text side of the two-stage plan).

Does an LLM, given a minimal part graph G and an instruction (no image), write correct graph ops?
70 arm-T instructions (bench/attach_cases.json, arm == "T"). Pre-registered reading (ops_ok of 70):
>= 56 "coarse editor passes"; 42-55 "partial: rules / prompt need work, one revision pre-registered";
< 42 "LLM side fails as specified". ops_ok = parsed AND no rule violation AND user marks ops_ok true.

    python bench/e4_editor.py --self-test                        # CPU, no torch
    # three answerers (MODERN_BASE_EVAL.md "E4"), each with its own --tag:
    python bench/e4_editor.py --run --tag qwen25_7b                     # Qwen2.5-7B-Instruct, transformers
    python bench/e4_editor.py --run --tag qwen_27b --backend openai --base-url http://localhost:8080/v1 \
        --model <gguf name> --max-new 8192                              # llama-server; key: env E4_API_KEY if remote
    python bench/e4_editor.py --dump-prompts DIR                        # for an outside answerer (Sonnet)
    python bench/e4_editor.py --import-answers FILE --tag sonnet --model sonnet   # jsonl {"id", "raw"}
    python bench/e4_editor.py --sheet --tag T                           # -> runs/e4/sheet_T.json
    python bench/e4_editor.py --score --tag T
    # placement subset (20 E1 hold cases; VLM sees the image):
    python bench/e4_editor.py --placement [--vlm Qwen/Qwen2.5-VL-7B-Instruct]   # -> runs/e4/placement.jsonl
    python bench/e4_editor.py --ref-sheet                        # images with target box -> runs/e4/ref/
    #   user fills runs/e4/wrist_ref.json {id: [x, y]} in ORIGINAL image pixels
    python bench/e4_editor.py --score-placement                  # pass: error <= 0.15 * box height, >= 15/20
    python bench/e4_editor.py --dry-render DIR                   # 3 cases, fake answer, no model

Op language: attach(obj, person.hand_L|hand_R), place(obj, person.part), release(person.hand_X),
pose(person.arm_L|arm_R, raise|lower|forward|across|bend), add(obj_id, kind), recolor(person.part, colour).
Answer: one fenced JSON block {"target": "p?", "ops": ["attach(...)", ...]}.
Graph: persons p1..pn = target + siblings in a deterministic shuffle (seeded by case id); each has parts
head, torso, upper_arm_L/R, forearm_L/R, hand_L/R, a `holds` list (empty: the data has no holding info),
and (default) its bbox in image pixels, so spatial words in the instruction can be resolved; --no-boxes drops them.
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

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "bench" / "attach_cases.json"
E1_CASES = ROOT / "runs" / "e1" / "cases.json"
OUT = ROOT / "runs" / "e4"
DEFAULT_LLM = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_VLM = "Qwen/Qwen2.5-VL-7B-Instruct"
N_CASES = 70
N_PLACE = 20
MAX_NEW = 400
MAX_NEW_RUN = [MAX_NEW]          # set from --max-new (thinking models need more)

PERSON_PARTS = ["head", "torso", "upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R",
                "hand_L", "hand_R"]
HANDS = ("hand_L", "hand_R")
ARMS = ("arm_L", "arm_R")
MOTIONS = ("raise", "lower", "forward", "across", "bend")
GARMENTS = ("jacket", "shirt", "dress", "coat", "sweater", "trousers", "skirt", "hat", "hair")
OPS = {"attach": 2, "place": 2, "release": 1, "pose": 2, "add": 2, "recolor": 2}


# ---------------------------------------------------------------- cases and graph
def load_cases():
    cs = [c for c in json.loads(CASES.read_text()) if c.get("arm") == "T"]
    return cs


def build_graph(case, boxes=True):
    """Minimal graph G for one case. Returns (graph dict, target person id)."""
    n = 1 + len(case["siblings"])
    rng = random.Random(int(hashlib.sha256(case["id"].encode()).hexdigest()[:12], 16))
    entries = [("target", case["target"])] + [("sib", b) for b in case["siblings"]]
    rng.shuffle(entries)
    persons, target_id = [], None
    for i, (kind, box) in enumerate(entries, 1):
        p = {"id": f"p{i}", "parts": list(PERSON_PARTS), "holds": []}
        if boxes:
            p["bbox"] = [int(v) for v in box]
        persons.append(p)
        if kind == "target":
            target_id = p["id"]
    assert len(persons) == n and target_id is not None
    graph = {"persons": persons, "objects": []}
    if boxes:
        graph["image_size"] = [int(v) for v in case["image_wh"]]
    return graph, target_id


# ---------------------------------------------------------------- prompt
SYSTEM = ("You edit a scene that is represented as a part graph. You never see the picture; you write "
          "graph operations as code. Answer with one fenced JSON block and nothing important outside it.")

USER_TMPL = """Scene graph G (JSON). Persons are p1..pN; L / R are from each person's own point of view. \
Each person has the parts listed; `holds` lists what their hands currently hold. \
{bbox_note}

{graph}

Instruction: {instruction}

Write the operations that turn G into the edited graph G'. Operations (the only ones allowed):
- add(obj_id, kind)                 create a new object, e.g. add(umbrella_1, umbrella)
- attach(obj_id, pK.hand_L|hand_R)  put an object in a hand (the object must have been added first)
- place(obj_id, pK.part)            put an object on a part (head, torso, ...), added first
- release(pK.hand_L|hand_R)         the hand lets go of what it holds
- pose(pK.arm_L|arm_R, raise|lower|forward|across|bend)   move an arm
- recolor(pK.part, colour)          part is a body part or one of: {garments}; colour is one word
Rules: a hand holds at most one object; release a hand before attaching a new object to it; an object \
is held by at most one hand; every object must be added before it is attached or placed.

{target_line} Reply with one \
block exactly like this (example format only, not the answer):
```json
{{"target": "p2", "ops": ["add(lantern_1, lantern)", "attach(lantern_1, p2.hand_R)", "pose(p2.arm_R, raise)"]}}
```"""


TARGET_PICK = 'First decide which person the instruction is about ("target"), then list the operations.'
TARGET_GIVEN = ('The instruction is about {t} (found by the segmenter; aiming is solved upstream). '
                'Use "target": "{t}" and list the operations.')


def make_prompt(case, graph, target=None):
    """target: the person id the segmenter found (default in --run / --sheet: aiming is solved by
    Sa2VA, and a text-only graph has no appearance to resolve "the man in the blue jacket");
    None = the LLM must pick it (--pick-target)."""
    bbox_note = ("Each person has a bbox [x1, y1, x2, y2] in image pixels (x to the right, y down); "
                 f"image_size is [width, height]. The persons are in no particular order."
                 if "image_size" in graph else "The persons are in no particular order.")
    return USER_TMPL.format(graph=json.dumps(graph, separators=(",", ":")),
                            instruction=case["instruction"], bbox_note=bbox_note,
                            garments=", ".join(GARMENTS),
                            target_line=TARGET_GIVEN.format(t=target) if target else TARGET_PICK)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- parser
FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\n?(.*?)```", re.DOTALL)


def parse_answer(text):
    """-> (parsed dict {"target": str, "ops": [str|dict]} or None, error str). Fenced block required;
    if several blocks parse, the last one wins (a model may echo the example first)."""
    if not isinstance(text, str):
        return None, "no text"
    blocks = FENCE.findall(text)
    if not blocks:
        return None, "no fenced block"
    err = "no valid block"
    found = None
    for b in blocks:
        try:
            d = json.loads(b.strip())
        except (ValueError, TypeError):
            err = "bad JSON"
            continue
        if not isinstance(d, dict) or not isinstance(d.get("target"), str) \
                or not isinstance(d.get("ops"), list):
            err = "JSON lacks target (str) / ops (list)"
            continue
        if not all(isinstance(o, (str, dict)) for o in d["ops"]):
            err = "ops must be strings"
            continue
        found = {"target": d["target"].strip(), "ops": d["ops"]}
    if found is None:
        return None, err
    return found, ""


def parse_op(op):
    """op str or {"op":..,"args":[..]} -> (name, [args]) or (None, reason)."""
    if isinstance(op, dict):
        name, args = op.get("op"), op.get("args")
        if not isinstance(name, str) or not isinstance(args, list):
            return None, "bad op object"
        return name, [str(a).strip() for a in args]
    m = re.match(r"^\s*([A-Za-z_]\w*)\s*\((.*)\)\s*$", op, re.DOTALL)
    if not m:
        return None, f"unparseable op {op!r}"
    inner = m.group(2).strip()
    args = [a.strip().strip("'\"").strip() for a in inner.split(",")] if inner else []
    return m.group(1), args


def split_ref(ref):
    """'p2.hand_L' -> ('p2', 'hand_L'); None if malformed."""
    if ref.count(".") != 1:
        return None
    a, b = ref.split(".")
    return (a, b) if a and b else None


# ---------------------------------------------------------------- rule checker
def check_rules(graph, parsed):
    """Deterministic rule check of an answer against graph G. Returns a list of violation strings."""
    v = []
    pids = {p["id"]: p for p in graph["persons"]}
    if parsed["target"] not in pids:
        v.append(f"target {parsed['target']!r} is not a person in G")
    objects = set(graph.get("objects", []))
    holder = {}                       # (person, hand) -> obj
    for p in graph["persons"]:
        for h in p.get("holds", []):
            if isinstance(h, dict) and "hand" in h and "object" in h:
                holder[(p["id"], h["hand"])] = h["object"]
                objects.add(h["object"])

    def person_part(ref, what):
        sp = split_ref(ref)
        if sp is None:
            v.append(f"{what}: {ref!r} is not person.part")
            return None
        if sp[0] not in pids:
            v.append(f"{what}: person {sp[0]!r} does not exist")
            return None
        return sp

    for i, op in enumerate(parsed["ops"]):
        name, args = parse_op(op)
        tag = f"op{i + 1}"
        if name is None:
            v.append(f"{tag}: {args}")
            continue
        if name not in OPS:
            v.append(f"{tag}: unknown op {name!r}")
            continue
        if len(args) != OPS[name] or any(a == "" for a in args):
            v.append(f"{tag}: {name} takes {OPS[name]} arguments, got {len(args)}")
            continue
        if name == "add":
            if args[0] in objects:
                v.append(f"{tag}: add: object {args[0]!r} already exists")
            else:
                objects.add(args[0])
        elif name == "attach":
            sp = person_part(args[1], f"{tag} attach")
            if sp is None:
                continue
            if sp[1] not in HANDS:
                v.append(f"{tag} attach: {args[1]!r} is not a hand (hand_L / hand_R)")
                continue
            ok = True
            if args[0] not in objects:
                v.append(f"{tag} attach: object {args[0]!r} was not added first")
                ok = False
            if (sp[0], sp[1]) in holder:
                v.append(f"{tag} attach: {args[1]} already holds {holder[(sp[0], sp[1])]!r}; release it first")
                ok = False
            elif args[0] in holder.values():
                v.append(f"{tag} attach: {args[0]!r} is already held by another hand")
                ok = False
            if ok:
                holder[(sp[0], sp[1])] = args[0]
        elif name == "place":
            sp = person_part(args[1], f"{tag} place")
            if sp is None:
                continue
            if sp[1] not in PERSON_PARTS:
                v.append(f"{tag} place: {sp[1]!r} is not a part of {sp[0]}")
            if args[0] not in objects:
                v.append(f"{tag} place: object {args[0]!r} was not added first")
        elif name == "release":
            sp = person_part(args[0], f"{tag} release")
            if sp is None:
                continue
            if sp[1] not in HANDS:
                v.append(f"{tag} release: {args[0]!r} is not a hand")
            elif (sp[0], sp[1]) not in holder:
                v.append(f"{tag} release: {args[0]} holds nothing")
            else:
                del holder[(sp[0], sp[1])]
        elif name == "pose":
            sp = person_part(args[0], f"{tag} pose")
            if sp is None:
                continue
            if sp[1] not in ARMS:
                v.append(f"{tag} pose: {args[0]!r} is not an arm (arm_L / arm_R)")
            if args[1] not in MOTIONS:
                v.append(f"{tag} pose: motion {args[1]!r} not in {'/'.join(MOTIONS)}")
        elif name == "recolor":
            sp = person_part(args[0], f"{tag} recolor")
            if sp is None:
                continue
            if sp[1] not in PERSON_PARTS and sp[1] not in GARMENTS:
                v.append(f"{tag} recolor: {sp[1]!r} is not a part or garment of {sp[0]}")
    return v


# ---------------------------------------------------------------- reading + readable ops
def reading(ops_ok):
    if ops_ok >= 56:
        return "coarse editor passes"
    if ops_ok >= 42:
        return "partial: rules / prompt need work, one revision pre-registered"
    return "LLM side fails as specified"


def _side(s):
    return {"L": "left", "R": "right"}.get(s[-1], s)


def render_op(op):
    name, args = parse_op(op)
    if name is None or name not in OPS or len(args) != OPS[name]:
        return f"[unreadable] {op}"
    try:
        if name == "add":
            return f"add object {args[0]} (a {args[1]})"
        if name == "attach":
            p, h = split_ref(args[1])
            return f"put {args[0]} in {p}'s {_side(h)} hand"
        if name == "place":
            p, part = split_ref(args[1])
            return f"place {args[0]} on {p}'s {part}"
        if name == "release":
            p, h = split_ref(args[0])
            return f"{p}'s {_side(h)} hand lets go"
        if name == "pose":
            p, a = split_ref(args[0])
            return f"{p}'s {_side(a)} arm: {args[1]}"
        p, part = split_ref(args[0])
        return f"recolor {p}'s {part} to {args[1]}"
    except (TypeError, ValueError):
        return f"[unreadable] {op}"


def sheet_entry(case, graph, target_id, answer):
    parsed = answer.get("parsed")
    return {"id": case["id"], "instruction": case["instruction"], "image": case["image"],
            "target_box": case["target"], "gt_target_person": target_id,
            "model_target": parsed["target"] if parsed else None,
            "ops": [render_op(o) for o in parsed["ops"]] if parsed else [],
            "parse_error": answer.get("parse_error", "") if not parsed else "",
            "violations": answer.get("violations", []),
            "target_ok": None, "ops_ok": None, "notes": ""}


# ---------------------------------------------------------------- generation backends
def gen_transformers(model_id):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(model_id)
    if "VL" in model_id:            # Qwen2.5-VL used text-only (no image in the messages)
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: PLC0415
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

    def gen(prompt):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=MAX_NEW_RUN[0], do_sample=False)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen


def gen_openai(base_url, model_id):
    key = os.environ.get("E4_API_KEY")   # optional for a local llama.cpp / vLLM server
    if not key and not re.match(r"https?://(localhost|127\.0\.0\.1|host\.docker\.internal)", base_url):
        raise SystemExit("set E4_API_KEY in the environment (the key is never read from args or logged)")
    url = base_url.rstrip("/") + "/chat/completions"

    def gen(prompt):
        body = json.dumps({"model": model_id, "temperature": 0, "max_tokens": MAX_NEW_RUN[0],
                           "messages": [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": prompt}]}).encode()
        hd = {"Content-Type": "application/json"}
        if key:
            hd["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=body, headers=hd)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:      # show the server's reason (never the key)
            raise SystemExit(f"HTTP {e.code} from {url}: {e.read()[:500].decode(errors='replace')}")
    return gen


def answers_path(tag):
    return OUT / f"answers_{tag}.jsonl"


def sheet_path(tag):
    return OUT / f"sheet_{tag}.json"


def strip_think(text):
    """Thinking models (Qwen3 etc.) put reasoning in <think>...</think>; judge only the answer."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def cmd_run(args):
    cs = load_cases()
    if len(cs) != N_CASES:
        raise SystemExit(f"expected {N_CASES} arm-T cases, found {len(cs)}; stopping")
    if args.limit:
        cs = cs[:args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    path = answers_path(args.tag)
    done = {(r["id"], r["prompt_sha"]) for r in read_jsonl(path)}
    gen = None
    for c in cs:
        graph, tid = build_graph(c, boxes=not args.no_boxes)
        prompt = make_prompt(c, graph, None if args.pick_target else tid)
        ps = sha(prompt)
        if (c["id"], ps) in done:
            continue
        if gen is None:
            gen = gen_openai(args.base_url, args.model) if args.backend == "openai" \
                else gen_transformers(args.model)
        raw = gen(prompt)
        parsed, err = parse_answer(strip_think(raw))
        viol = check_rules(graph, parsed) if parsed else []
        rec = {"id": c["id"], "model": args.model, "prompt_sha": ps, "gt_target_person": tid,
               "raw": raw, "parsed": parsed, "parse_error": err, "violations": viol}
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{c['id']:<28} parsed={parsed is not None} violations={len(viol)}", flush=True)
    print(f"answers -> {path}")


# ---------------------------------------------------------------- sheet and score
def latest_answers(path):
    """Last record per id (a rerun with a new prompt supersedes)."""
    d = {}
    for r in read_jsonl(path):
        d[r["id"]] = r
    return d


def cmd_dump_prompts(args):
    """Write the exact prompts (system + user) for an answerer outside this script."""
    d = Path(args.dump_prompts)
    d.mkdir(parents=True, exist_ok=True)
    (d / "SYSTEM.txt").write_text(SYSTEM)
    cs = load_cases()
    for c in cs:
        graph, tid = build_graph(c, boxes=not args.no_boxes)
        (d / f"{c['id']}.txt").write_text(make_prompt(c, graph, None if args.pick_target else tid))
    print(f"{len(cs)} prompts -> {d}")


def cmd_import(args):
    """--import-answers FILE: jsonl of {"id", "raw"} from an outside answerer -> answers_<tag>.jsonl,
    parsed and rule-checked exactly as --run does."""
    path = answers_path(args.tag)
    OUT.mkdir(parents=True, exist_ok=True)
    cs = {c["id"]: c for c in load_cases()}
    n = 0
    for r in read_jsonl(Path(args.import_answers)):
        c = cs[r["id"]]
        graph, tid = build_graph(c, boxes=not args.no_boxes)
        ps = sha(make_prompt(c, graph, None if args.pick_target else tid))
        parsed, err = parse_answer(strip_think(r["raw"]))
        viol = check_rules(graph, parsed) if parsed else []
        with path.open("a") as f:
            f.write(json.dumps({"id": c["id"], "model": args.model, "prompt_sha": ps,
                                "gt_target_person": tid, "raw": r["raw"], "parsed": parsed,
                                "parse_error": err, "violations": viol}) + "\n")
        n += 1
    print(f"{n} answers -> {path}")


def cmd_sheet(args):
    cs = load_cases()
    ans = latest_answers(answers_path(args.tag))
    sp = sheet_path(args.tag)
    old = {e["id"]: e for e in json.loads(sp.read_text())} if sp.exists() else {}
    out = []
    for c in cs:
        if c["id"] not in ans:
            continue
        graph, tid = build_graph(c, boxes=not args.no_boxes)
        e = sheet_entry(c, graph, tid, ans[c["id"]])
        o = old.get(c["id"])
        if o:                                  # never lose the user's judgments
            for k in ("target_ok", "ops_ok", "notes"):
                e[k] = o.get(k, e[k])
        out.append(e)
    sp.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} entries -> {sp}")


def cmd_score(args):
    cs = load_cases()
    ans = latest_answers(answers_path(args.tag))
    sp = sheet_path(args.tag)
    sheet = {e["id"]: e for e in json.loads(sp.read_text())} if sp.exists() else {}
    n = len(cs)
    missing = [c["id"] for c in cs if c["id"] not in ans]
    pf = [i for i, r in ans.items() if r["parsed"] is None]
    viol = [i for i, r in ans.items() if r["parsed"] is not None and r["violations"]]
    auto_t = sum(1 for r in ans.values() if r["parsed"] and r["parsed"]["target"] == r["gt_target_person"])
    t_ok = sum(1 for e in sheet.values() if e.get("target_ok") is True)
    o_ok = sum(1 for i, e in sheet.items()
               if e.get("ops_ok") is True and i in ans and ans[i]["parsed"] is not None
               and not ans[i]["violations"])
    unjudged = sum(1 for c in cs if sheet.get(c["id"], {}).get("ops_ok") is None)
    print(f"cases {n}; answered {len(ans)}; missing {len(missing)}")
    print(f"parse failures      : {len(pf)}")
    print(f"rule violations     : {len(viol)} cases (parsed answers with >= 1 violation)")
    print(f"target match (auto) : {auto_t}   [answer target == the construction's target person]")
    print(f"target_ok (user)    : {t_ok}")
    print(f"ops_ok (user, parsed, no violations): {o_ok} / {n}")
    prov = "" if not unjudged and not missing else f" (PROVISIONAL: {unjudged} unjudged, {len(missing)} unanswered)"
    print(f"reading: {reading(o_ok)}{prov}")


# ---------------------------------------------------------------- placement subset
def placement_ids():
    e1 = json.loads(E1_CASES.read_text())["cases"][:N_PLACE]
    arm_t = {c["id"] for c in load_cases()}
    ids = [c["id"] for c in e1]
    notT = [i for i in ids if i not in arm_t]
    return ids, notT


def parse_wrist(text, w, h):
    """Strict. -> (ok, (x, y) or None, error). Exactly {"wrist": [x, y]}, two numbers, inside [0,w]x[0,h]."""
    if not isinstance(text, str):
        return False, None, "no text"
    m = re.search(r"\{[^{}]*\"wrist\"[^{}]*\}", text, re.DOTALL)
    if not m:
        return False, None, "format: no {\"wrist\": [x, y]} object"
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return False, None, "format: bad JSON"
    v = d.get("wrist")
    if not isinstance(v, list) or len(v) != 2 or not all(
            isinstance(a, (int, float)) and not isinstance(a, bool) for a in v):
        n = len(v) if isinstance(v, list) else "non-list"
        return False, None, f"format: wrist must be 2 numbers [x, y], got {n}"
    x, y = float(v[0]), float(v[1])
    if not (0 <= x <= w and 0 <= y <= h):
        return False, None, f"out of range: ({x}, {y}) outside {w}x{h}"
    return True, (x, y), ""


def vlm_size(w, h, max_pixels=1003520, mult=28):
    """Size the VLM actually sees: multiples of 28, area <= max_pixels (so the processor does not resize again)."""
    s = min(1.0, math.sqrt(max_pixels / (w * h)))
    return max(mult, int(w * s) // mult * mult), max(mult, int(h * s) // mult * mult)


def placement_prompt(case, size, box):
    w, h = size
    return (f"This image is {w} x {h} pixels (x to the right, y down, origin top-left). "
            f"The person to edit is inside the box [x1, y1, x2, y2] = {box} (same pixel units). "
            f"Instruction: {case['instruction']}\n"
            "Imagine the instruction carried out. Give the pixel position of the wrist of the hand "
            "that holds the new object, in the edited image. Answer with only JSON of this form: "
            '{"wrist": [x, y]} -- one point, exactly two numbers, in the pixel units above. '
            "Do not answer with a box.")


def cmd_placement(args):
    from PIL import Image  # noqa: PLC0415
    ids, notT = placement_ids()
    if notT:
        print(f"WARNING: {len(notT)} of the first {N_PLACE} E1 hold ids are not arm-T: {notT}; skipped")
    ids = [i for i in ids if i not in notT]
    by = {c["id"]: c for c in load_cases()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "placement.jsonl"
    done = {(r["id"], r["model"]) for r in read_jsonl(path)}
    import torch  # noqa: PLC0415
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: PLC0415
    proc = AutoProcessor.from_pretrained(args.vlm)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.vlm, torch_dtype=torch.bfloat16, device_map="auto")
    for i in ids:
        if (i, args.vlm) in done:
            continue
        c = by[i]
        img = Image.open(ROOT / c["image"]).convert("RGB")
        ow, oh = img.size
        w, h = vlm_size(ow, oh)
        sx, sy = ow / w, oh / h
        box = [round(c["target"][0] / sx), round(c["target"][1] / sy),
               round(c["target"][2] / sx), round(c["target"][3] / sy)]
        prompt = placement_prompt(c, (w, h), box)
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img.resize((w, h))], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=60, do_sample=False)
        raw = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        ok, xy, err = parse_wrist(raw, w, h)
        rec = {"id": i, "model": args.vlm, "sent_size": [w, h], "orig_size": [ow, oh], "raw": raw,
               "ok": ok, "error": err, "wrist": [xy[0] * sx, xy[1] * sy] if ok else None}
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{i:<26} ok={ok} {err}", flush=True)
    print(f"placement answers -> {path}")


def cmd_ref_sheet(args):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    ids, notT = placement_ids()
    ids = [i for i in ids if i not in notT]
    by = {c["id"]: c for c in load_cases()}
    d = OUT / "ref"
    d.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(ids, 1):
        c = by[i]
        im = Image.open(ROOT / c["image"]).convert("RGB")
        ImageDraw.Draw(im).rectangle([int(v) for v in c["target"]], outline=(0, 255, 0),
                                     width=max(3, im.size[0] // 300))
        im.save(d / f"{n:02d}_{i}.png")
    tpl = OUT / "wrist_ref.template.json"
    tpl.write_text(json.dumps({i: None for i in ids}, indent=1))
    print(f"{len(ids)} images -> {d} (original pixel size; target box in green). "
          f"Click the holding wrist AFTER the edit would be done (where it would be), "
          f"write {{id: [x, y]}} in ORIGINAL pixels to {OUT / 'wrist_ref.json'} (template: {tpl}).")


def score_placement_core(ids, answers, refs, boxes):
    """-> (n_pass, rows). answers: id -> record; refs: id -> [x, y]; boxes: id -> [x1,y1,x2,y2]."""
    n_pass, rows = 0, []
    for i in ids:
        a, r = answers.get(i), refs.get(i)
        if r is None:
            rows.append((i, "no reference"))
            continue
        if a is None:
            rows.append((i, "no answer"))
            continue
        if not a["ok"]:
            rows.append((i, f"FAIL {a['error']}"))
            continue
        bh = boxes[i][3] - boxes[i][1]
        err = math.hypot(a["wrist"][0] - r[0], a["wrist"][1] - r[1])
        ok = err <= 0.15 * bh
        n_pass += ok
        rows.append((i, f"{'pass' if ok else 'FAIL'} err {err:.0f}px vs {0.15 * bh:.0f}px"))
    return n_pass, rows


def cmd_score_placement(args):
    ids, notT = placement_ids()
    ids = [i for i in ids if i not in notT]
    by = {c["id"]: c for c in load_cases()}
    rp = OUT / "wrist_ref.json"
    refs = {k: v for k, v in json.loads(rp.read_text()).items() if v} if rp.exists() else {}
    ans = latest_answers(OUT / "placement.jsonl")
    n_pass, rows = score_placement_core(ids, ans, refs, {i: by[i]["target"] for i in ids})
    for i, s in rows:
        print(f"{i:<26} {s}")
    nref = sum(1 for i in ids if i in refs)
    fmt = sum(1 for a in ans.values() if not a["ok"])
    print(f"pass {n_pass} / {len(ids)}; references {nref}; answers {len(ans)}; format/range failures {fmt}")
    done = nref == len(ids) and len(ans) >= len(ids)
    print(f"reading: {'PASS' if n_pass >= 15 else 'FAIL'} (>= 15/{len(ids)})"
          + ("" if done else " (PROVISIONAL: references or answers incomplete)"))


# ---------------------------------------------------------------- dry render
def cmd_dry(args):
    d = Path(args.dry_render)
    d.mkdir(parents=True, exist_ok=True)
    sheet = []
    for c in load_cases()[:3]:
        graph, tid = build_graph(c, boxes=not args.no_boxes)
        prompt = make_prompt(c, graph, None if args.pick_target else tid)
        raw = ("Here you go.\n```json\n" + json.dumps({"target": tid, "ops": [
            "add(thing_1, thing)", f"attach(thing_1, {tid}.hand_R)", f"pose({tid}.arm_R, raise)",
            f"attach(thing_1, {tid}.hand_L)"]}) + "\n```\nDone.")
        parsed, err = parse_answer(raw)  # dry render
        viol = check_rules(graph, parsed) if parsed else []
        (d / f"{c['id']}.prompt.txt").write_text(prompt)
        rec = {"id": c["id"], "parsed": parsed, "parse_error": err, "violations": viol}
        sheet.append(sheet_entry(c, graph, tid, rec))
    (d / "sheet.json").write_text(json.dumps(sheet, indent=1))
    print(json.dumps(sheet[0], indent=1))
    print(f"dry render -> {d}")


# ---------------------------------------------------------------- self-test
def self_test():
    ok = 0

    def eq(a, b, msg):
        nonlocal ok
        assert a == b, f"FAIL {msg}: {a!r} != {b!r}"
        ok += 1

    good = '```json\n{"target": "p2", "ops": ["add(cup_1, cup)", "attach(cup_1, p2.hand_L)"]}\n```'
    p, e = parse_answer(good)
    eq(p["target"], "p2", "good target")
    eq(len(p["ops"]), 2, "good ops")
    p, e = parse_answer("Sure! Here:\n" + good + "\nHope it helps ``` not a block")
    eq(p is not None and p["target"], "p2", "text around")
    eq(parse_answer("I would add a cup to p2's hand.")[0], None, "no block")
    eq(parse_answer('```json\n{"target": "p2", "ops": [}\n```')[0], None, "bad JSON")
    eq(parse_answer('```json\n{"target": "p2"}\n```')[0], None, "missing ops")
    eq(parse_answer('{"target": "p2", "ops": []}')[0], None, "unfenced JSON rejected")
    two = '```json\n{"target":"p1","ops":[]}\n```\nno, rather\n```json\n{"target":"p3","ops":[]}\n```'
    eq(parse_answer(two)[0]["target"], "p3", "last block wins")

    g = {"persons": [{"id": "p1", "parts": PERSON_PARTS, "holds": []},
                     {"id": "p2", "parts": PERSON_PARTS, "holds": [{"hand": "hand_R", "object": "pole_9"}]}],
         "objects": []}

    def viol(target, ops, graph=g):
        return check_rules(graph, {"target": target, "ops": ops})

    eq(viol("p1", ["add(cup_1, cup)", "attach(cup_1, p1.hand_L)", "pose(p1.arm_L, raise)",
                   "recolor(p1.jacket, red)", "place(cup_1, p1.head)"]), [], "valid sequence")
    eq(viol("p1", ["add(c_1, cup)", "release(p1.hand_L)"]) != [], True, "release of empty hand")
    eq(viol("p1", ["add(c_1, cup)", "attach(c_1, p1.hand_L)", "release(p1.hand_L)",
                   "add(d_1, cup)", "attach(d_1, p1.hand_L)"]), [], "release then reattach valid")
    eq(len(viol("p9", [])), 1, "target not in G")
    eq(len(viol("p1", ["attach(cup_1, p1.hand_L)"])), 1, "attach before add")
    eq(len(viol("p1", ["add(c_1, cup)", "attach(c_1, p1.hand_X)"])), 1, "nonexistent hand")
    eq(len(viol("p1", ["add(c_1, cup)", "attach(c_1, p7.hand_L)"])), 1, "nonexistent person")
    eq(len(viol("p1", ["add(c_1, cup)", "attach(c_1, p1.head)"])), 1, "attach to non-hand")
    eq(len(viol("p1", ["add(c_1, cup)", "add(d_1, cup)", "attach(c_1, p1.hand_L)",
                       "attach(d_1, p1.hand_L)"])), 1, "second object on one hand")
    eq(len(viol("p2", ["add(c_1, cup)", "attach(c_1, p2.hand_R)"])), 1, "hand already holds (from G)")
    eq(viol("p2", ["add(c_1, cup)", "release(p2.hand_R)", "attach(c_1, p2.hand_R)"]), [], "release G hold")
    eq(len(viol("p1", ["add(c_1, cup)", "attach(c_1, p1.hand_L)", "attach(c_1, p1.hand_R)"])), 1,
       "object in two hands")
    eq(len(viol("p1", ["pose(p1.leg_L, raise)"])), 1, "pose on non-arm")
    eq(len(viol("p9", ["pose(p9.arm_L, raise)"])), 2, "pose on missing person (+ target)")
    eq(len(viol("p1", ["pose(p1.arm_L, wave)"])), 1, "unknown motion")
    eq(len(viol("p1", ["dance(p1)"])), 1, "unknown op")
    eq(len(viol("p1", ["attach(c_1)"])), 1, "wrong arity")
    eq(len(viol("p1", ["place(c_1, p1.head)"])), 1, "place before add")
    eq(len(viol("p1", ["add(c_1, cup)", "place(c_1, p1.tail)"])), 1, "place on missing part")
    eq(len(viol("p1", ["recolor(p1.wings, red)"])), 1, "recolor unknown part")
    eq(len(viol("p1", ["add(c_1, cup)", "add(c_1, cup)"])), 1, "duplicate add")
    eq(parse_op({"op": "pose", "args": ["p1.arm_L", "raise"]}), ("pose", ["p1.arm_L", "raise"]), "dict op")

    eq(reading(70), "coarse editor passes", "r70")
    eq(reading(56), "coarse editor passes", "r56")
    eq(reading(55), "partial: rules / prompt need work, one revision pre-registered", "r55")
    eq(reading(42), "partial: rules / prompt need work, one revision pre-registered", "r42")
    eq(reading(41), "LLM side fails as specified", "r41")

    eq(parse_wrist('{"wrist": [100, 200]}', 640, 480), (True, (100.0, 200.0), ""), "wrist in range")
    eq(parse_wrist('Answer: {"wrist": [100.5, 200]} ok', 640, 480)[0], True, "wrist text around")
    r = parse_wrist('{"wrist": [100, 700]}', 640, 480)
    eq((r[0], r[2].startswith("out of range")), (False, True), "wrist out of range")
    r = parse_wrist('{"wrist": [10, 20, 300, 400]}', 640, 480)
    eq((r[0], "format" in r[2]), (False, True), "wrist 4 numbers rejected")
    eq(parse_wrist("(100, 200)", 640, 480)[0], False, "wrist no json")
    eq(parse_wrist('{"wrist": ["a", 2]}', 640, 480)[0], False, "wrist non-number")
    w, h = vlm_size(1440, 1080)
    eq((w % 28, h % 28, w * h <= 1003520), (0, 0, True), "vlm_size")
    n, rows = score_placement_core(["a", "b"], {"a": {"ok": True, "wrist": [10, 10]},
                                                "b": {"ok": False, "error": "format"}},
                                   {"a": [12, 11], "b": [0, 0]},
                                   {"a": [0, 0, 50, 100], "b": [0, 0, 50, 100]})
    eq(n, 1, "placement scoring")

    cs = load_cases()
    if len(cs) != N_CASES:
        raise SystemExit(f"expected {N_CASES} arm-T cases, found {len(cs)}")
    ok += 1
    firsts = set()
    for c in cs:
        g1, t1 = build_graph(c)
        g2, t2 = build_graph(c)
        eq((g1, t1), (g2, t2), "graph deterministic " + c["id"])
        eq(len(g1["persons"]), 1 + len(c["siblings"]), "person count " + c["id"])
        tp = next(p for p in g1["persons"] if p["id"] == t1)
        eq(tp["bbox"], [int(v) for v in c["target"]], "target bbox " + c["id"])
        firsts.add(t1)
    eq(len(firsts) > 1 and firsts != {"p1"}, True, "target shuffled across cases")
    for c in cs[:3]:
        g1, t1 = build_graph(c, boxes=False)
        eq("bbox" in g1["persons"][0], False, "no-boxes")
        pr = make_prompt(c, build_graph(c)[0])
        eq(c["instruction"] in pr, True, "instruction verbatim")
    print(f"self-test OK ({ok} checks)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--placement", action="store_true")
    ap.add_argument("--ref-sheet", action="store_true")
    ap.add_argument("--score-placement", action="store_true")
    ap.add_argument("--dry-render", metavar="DIR")
    ap.add_argument("--model", default=DEFAULT_LLM)
    ap.add_argument("--vlm", default=DEFAULT_VLM)
    ap.add_argument("--backend", choices=["transformers", "openai"], default="transformers")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--no-boxes", action="store_true", help="omit person bboxes from the graph")
    ap.add_argument("--tag", default="qwen25_7b", help="answer set name: answers_<tag>.jsonl, sheet_<tag>.json")
    ap.add_argument("--max-new", type=int, default=MAX_NEW, help="max new tokens (thinking models: 4096+)")
    ap.add_argument("--dump-prompts", metavar="DIR")
    ap.add_argument("--import-answers", metavar="FILE", help='jsonl {"id", "raw"} -> answers_<tag>.jsonl')
    ap.add_argument("--pick-target", action="store_true",
                    help="the LLM picks the target from the text (default: given, as Sa2VA finds it)")
    ap.add_argument("--limit", type=int, default=0, help="--run only the first N cases (debug)")
    a = ap.parse_args()
    MAX_NEW_RUN[0] = a.max_new
    if a.self_test:
        self_test()
    elif a.run:
        if a.backend == "openai" and not a.base_url:
            raise SystemExit("--backend openai needs --base-url")
        cmd_run(a)
    elif a.sheet:
        cmd_sheet(a)
    elif a.score:
        cmd_score(a)
    elif a.placement:
        cmd_placement(a)
    elif a.ref_sheet:
        cmd_ref_sheet(a)
    elif a.score_placement:
        cmd_score_placement(a)
    elif a.dump_prompts:
        cmd_dump_prompts(a)
    elif a.import_answers:
        cmd_import(a)
    elif a.dry_render:
        cmd_dry(a)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
