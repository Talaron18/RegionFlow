"""E4 review page: one self-contained HTML file to check the judged answer sheets by eye.

    python bench/e4_review.py                    # -> runs/e4/review.html (open in any browser)
    python bench/e4_review.py --apply FILE       # merge the page's exported corrections into
                                                 # runs/e4/sheet_<tag>.json (user's verdict wins)
    python bench/e4_review.py --self-test

Each case shows the image with every person boxed and labelled with the graph id the models saw
(p1..pN; the target in green), the instruction, and per model: the ops in plain words, rule
violations, Claude's first-pass verdict + note, and a control for the user's verdict (agree /
right / wrong) and note. Choices are kept in the browser (localStorage) and exported as JSON.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_editor as E  # noqa: E402

TAGS = ("sonnet", "deepseek", "qwen_27b", "qwen25_7b")
NAMES = {"sonnet": "Sonnet", "deepseek": "DeepSeek", "qwen_27b": "Qwen3.8-27B",
         "qwen25_7b": "Qwen2.5-VL-7B"}
SIDE = {"L": "left", "R": "right"}
POSE = {"raise": "raises {}", "lower": "lowers {}", "forward": "holds {} forward",
        "across": "moves {} across the body", "bend": "bends {}"}
CALL = re.compile(r"^\s*(\w+)\s*\((.*)\)\s*$")


def ref(x):
    """p3.hand_R -> "p3's right hand"; p3.upper_arm_L -> "p3's left upper arm"."""
    m = re.match(r"^(p\d+)\.(\w+?)(?:_([LR]))?$", x.strip())
    if not m:
        return x.strip()
    p, part, s = m.groups()
    part = part.replace("_", " ")
    return f"{p}'s {SIDE[s] + ' ' if s else ''}{part}"


def plain(op):
    """One op (string or {"op","args"}) -> plain words."""
    if isinstance(op, dict):
        name, args = op.get("op", "?"), [str(a) for a in op.get("args", [])]
    else:
        m = CALL.match(str(op))
        if not m:
            return f"(unreadable) {op}"
        name, args = m.group(1), [a.strip() for a in m.group(2).split(",")] if m.group(2).strip() else []
    a = args + ["?"] * 3
    if name == "add":
        return f"adds a new {a[1].replace('_', ' ')} (“{a[0]}”)"
    if name == "attach":
        return f"puts “{a[0]}” in {ref(a[1])}"
    if name == "place":
        return f"puts “{a[0]}” on {ref(a[1])}"
    if name == "release":
        return f"{ref(a[0])} lets go of what it holds"
    if name == "pose":
        arm = ref(a[0])
        return POSE.get(a[1], a[1] + " {}").format(arm)
    if name == "recolor":
        return f"turns {ref(a[0])} {a[1].replace('_', ' ')}"
    return f"{name}({', '.join(args)})"


def thumb(case, graph, tid, width=600):
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415
    im = Image.open(case["image"]).convert("RGB")
    s = width / im.size[0]
    im = im.resize((width, int(im.size[1] * s)))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for p in graph["persons"]:
        b = [v * s for v in p["bbox"]]
        col = (0, 230, 60) if p["id"] == tid else (255, 200, 0)
        d.rectangle(b, outline=col, width=3 if p["id"] == tid else 2)
        tw = d.textlength(p["id"], font=font)
        d.rectangle([b[0], b[1], b[0] + tw + 8, b[1] + 20], fill=col)
        d.text((b[0] + 4, b[1] + 1), p["id"], fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=68)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mut:#6b6b70;--line:#e3e1dc;--ok:#1f7a3a;--okbg:#e6f4ea;
--bad:#a8261d;--badbg:#fbe9e7;--warn:#8a5a00;--warnbg:#fff4d6;--acc:#2b59c3}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#151517;--card:#1f1f22;--ink:#ececee;
--mut:#9a9aa2;--line:#333338;--ok:#6fd08c;--okbg:#17321f;--bad:#ff8a80;--badbg:#3a1a18;--warn:#ffcc66;
--warnbg:#3a3015;--acc:#8fb0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);
padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
header h1{font-size:17px;margin:0 8px 0 0}header .tally{color:var(--mut);font-size:13px}
button,select{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);
border-radius:6px;padding:4px 10px;cursor:pointer}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
main{max-width:1180px;margin:0 auto;padding:16px}
.case{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:0 0 18px;padding:14px;
display:grid;grid-template-columns:minmax(0,420px) minmax(0,1fr);gap:16px}
@media (max-width:820px){.case{grid-template-columns:1fr}}
.case img{width:100%;border-radius:6px;display:block}
.meta{font-size:12px;color:var(--mut);margin:6px 0 0}
.instr{font-weight:600;margin:0 0 4px}.kind{display:inline-block;font-size:11px;text-transform:uppercase;
letter-spacing:.04em;color:var(--mut);border:1px solid var(--line);border-radius:4px;padding:0 5px;margin-right:6px}
.ans{border-top:1px solid var(--line);padding:9px 0 6px}.ans:first-of-type{border-top:0}
.ans h3{font-size:13px;margin:0 0 4px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.badge{font-size:12px;font-weight:600;border-radius:4px;padding:1px 7px}
.b-ok{color:var(--ok);background:var(--okbg)}.b-bad{color:var(--bad);background:var(--badbg)}
.b-warn{color:var(--warn);background:var(--warnbg)}
ol{margin:2px 0 4px 18px;padding:0}li{margin:1px 0}code{font-size:12px;color:var(--mut)}
.viol{color:var(--bad);font-size:13px}.note{color:var(--mut);font-size:13px;font-style:italic}
.you{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:4px}
.you label{font-size:13px;border:1px solid var(--line);border-radius:6px;padding:2px 8px;cursor:pointer}
.you input[type=radio]{margin:0 4px 0 0}.you input[type=text]{flex:1;min-width:160px;font:inherit;font-size:13px;
border:1px solid var(--line);border-radius:6px;padding:3px 8px;background:var(--bg);color:var(--ink)}
.changed{outline:2px solid var(--acc);outline-offset:3px;border-radius:6px}
.hide-names .mname{visibility:hidden}.raw{display:none}.show-raw .raw{display:block}
"""

JS = r"""
const KEY='e4review-v1';let st={};try{st=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}tally()}
function tally(){let n=0,ch=0;document.querySelectorAll('.ans').forEach(a=>{const k=a.dataset.k;const v=st[k];
 if(v&&v.v){n++;if(v.v!=='agree')ch++}});document.getElementById('tally').textContent=
 `${n} of ${document.querySelectorAll('.ans').length} answers checked · ${ch} changed`}
document.querySelectorAll('.ans').forEach(a=>{const k=a.dataset.k,s=st[k]||{};
 a.querySelectorAll('input[type=radio]').forEach(r=>{if(r.value===s.v)r.checked=true;
  r.addEventListener('change',()=>{st[k]=Object.assign(st[k]||{},{v:r.value});mark(a);save()})});
 const t=a.querySelector('input[type=text]');if(s.n)t.value=s.n;
 t.addEventListener('input',()=>{st[k]=Object.assign(st[k]||{},{n:t.value});save()});mark(a)});
function mark(a){const s=st[a.dataset.k]||{};const c=a.dataset.claude;
 a.querySelector('.you').classList.toggle('changed',!!s.v&&s.v!=='agree'&&s.v!==c)}
document.getElementById('exp').onclick=()=>{const out={};document.querySelectorAll('.ans').forEach(a=>{
 const [tag,id]=a.dataset.k.split('|');const s=st[a.dataset.k];if(!s||(!s.v&&!s.n))return;
 (out[tag]=out[tag]||{})[id]={verdict:s.v||null,note:s.n||''}});
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});const u=URL.createObjectURL(b);
 const l=document.createElement('a');l.href=u;l.download='e4_review_corrections.json';l.click()};
document.getElementById('names').onchange=e=>document.body.classList.toggle('hide-names',e.target.checked);
document.getElementById('raw').onchange=e=>document.body.classList.toggle('show-raw',e.target.checked);
document.getElementById('flt').onchange=e=>{const v=e.target.value;document.querySelectorAll('.case').forEach(c=>{
 c.style.display=(v==='all'||c.dataset.kind===v||(v==='disagree'&&c.dataset.split==='1'))?'':'none'})};
tally();
"""


def build(out: Path):
    cs = E.load_cases()
    ans = {t: {r["id"]: r for r in E.read_jsonl(E.answers_path(t))} for t in TAGS if E.answers_path(t).exists()}
    sheets = {t: {e["id"]: e for e in json.loads(E.sheet_path(t).read_text())}
              for t in ans if E.sheet_path(t).exists()}
    tags = [t for t in TAGS if t in ans]
    parts = []
    for n, c in enumerate(cs, 1):
        graph, tid = E.build_graph(c)
        kind = c.get("attach_kind") or "recolour"
        verdicts = {sheets.get(t, {}).get(c["id"], {}).get("ops_ok") for t in tags}
        rows = []
        for t in tags:
            r = ans[t][c["id"]]
            e = sheets.get(t, {}).get(c["id"], {})
            ok = e.get("ops_ok")
            viol = r.get("violations") or []
            counted = bool(ok) and r["parsed"] is not None and not viol
            if r["parsed"] is None:
                body = f'<p class="viol">Could not be read: {html.escape(r.get("parse_error") or "")}</p>'
            else:
                lis = "".join(f"<li>{html.escape(plain(o))} <code>{html.escape(str(o))}</code></li>"
                              for o in r["parsed"]["ops"])
                tgt = r["parsed"].get("target")
                tw = "" if tgt == tid else f'<p class="viol">Chose target {html.escape(str(tgt))}, not {tid}</p>'
                body = f"<ol>{lis}</ol>{tw}"
            if viol:
                body += "".join(f'<div class="viol">Rule break: {html.escape(v)}</div>' for v in viol)
            badge = ('<span class="badge b-ok">Claude: right</span>' if counted else
                     '<span class="badge b-warn">Claude: right, but a rule break</span>' if ok else
                     '<span class="badge b-bad">Claude: wrong</span>' if ok is False else
                     '<span class="badge">not judged</span>')
            note = f'<p class="note">{html.escape(e.get("notes", ""))}</p>' if e.get("notes") else ""
            raw = f'<pre class="raw">{html.escape(r.get("raw", "")[-1500:])}</pre>'
            k = f"{t}|{c['id']}"
            rows.append(f"""<div class="ans" data-k="{k}" data-claude="{'right' if ok else 'wrong'}">
<h3><span class="mname">{NAMES[t]}</span>{badge}</h3>{body}{note}{raw}
<div class="you"><label><input type="radio" name="{k}" value="agree">agree</label>
<label><input type="radio" name="{k}" value="right">right</label>
<label><input type="radio" name="{k}" value="wrong">wrong</label>
<input type="text" placeholder="your note"></div></div>""")
        parts.append(f"""<section class="case" id="{c['id']}" data-kind="{kind}" data-split="{int(len(verdicts) > 1)}">
<div><img loading="lazy" src="{thumb(c, graph, tid)}" alt="{html.escape(c['id'])}">
<p class="meta">#{n} · {html.escape(c['id'])} · target <b>{tid}</b> (green). Boxes show the ids the models saw;
left / right are the person's own.</p></div>
<div><p class="instr"><span class="kind">{kind}</span>{html.escape(c['instruction'])}</p>{''.join(rows)}</div></section>""")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>E4 answer review</title>
<style>{CSS}</style></head><body><header><h1>E4 answer review</h1>
<span class="tally" id="tally"></span>
<select id="flt"><option value="all">all 70 cases</option><option value="disagree">models disagree</option>
<option value="hold">hold</option><option value="wear">wear</option><option value="onbody">on-body</option>
<option value="recolour">recolour</option></select>
<label><input type="checkbox" id="names"> hide model names</label>
<label><input type="checkbox" id="raw"> show raw answers</label>
<button class="primary" id="exp">Export my corrections</button></header>
<main><p class="meta">Rubric: right object added; attached / placed on the target, on the hand or part the
instruction names (either hand if none); arm pose consistent with the instruction (raised / above the head → raise;
no pose needed if the hand need not move; arms around friends must move); recolour on the named garment, not the
torso; nothing else changed (restating the person's description as a recolour counts as a change). A rule break
or an unreadable answer is not counted even if the ops are right. Your choice: <b>agree</b> keeps Claude's
verdict; <b>right / wrong</b> overrides it. Choices stay in this browser; export when done.</p>
{''.join(parts)}</main><script>{JS}</script></body></html>"""
    out.write_text(page, encoding="utf-8")
    print(f"{len(cs)} cases x {len(tags)} models -> {out} ({out.stat().st_size // 1024} KB)")


def apply(path: Path):
    corr = json.loads(Path(path).read_text())
    for tag, items in corr.items():
        sp = E.sheet_path(tag)
        sh = json.loads(sp.read_text())
        n = 0
        for e in sh:
            c = items.get(e["id"])
            if not c:
                continue
            if c.get("verdict") in ("right", "wrong"):
                new = c["verdict"] == "right"
                if new != e.get("ops_ok"):
                    e["notes"] = (e.get("notes", "") + f" [user: {'right' if new else 'wrong'}]").strip()
                e["ops_ok"] = new
                n += 1
            if c.get("note"):
                e["notes"] = (e.get("notes", "") + f" [user note: {c['note']}]").strip()
            if c.get("verdict"):
                e["judged_by"] = "Claude first pass; checked by the user"
        sp.write_text(json.dumps(sh, indent=1))
        print(f"{tag}: {n} verdicts set by the user -> {sp}")


def self_test():
    assert plain("attach(flag_1, p3.hand_R)") == "puts “flag_1” in p3's right hand"
    assert plain("pose(p2.arm_L, raise)") == "raises p2's left arm"
    assert plain("recolor(p1.jacket, light_grey)") == "turns p1's jacket light grey"
    assert plain("add(umbrella_1, umbrella)").startswith("adds a new umbrella")
    assert plain({"op": "place", "args": ["hat_1", "p4.head"]}) == "puts “hat_1” on p4's head"
    assert plain("release(p5.hand_L)") == "p5's left hand lets go of what it holds"
    assert plain("garbage").startswith("(unreadable)")
    assert ref("p2.upper_arm_L") == "p2's left upper arm"
    print("SELF-TEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(E.OUT / "review.html"))
    ap.add_argument("--apply", metavar="FILE")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.apply:
        apply(Path(a.apply))
    else:
        build(Path(a.out))


if __name__ == "__main__":
    main()
