"""A live training page: <out>/log.html, rewritten by bench/e1b_train.py at every log line (every 10 steps).

The page embeds the run's train_config.json and train_log.jsonl and reloads itself every 30 s, so it works
opened straight from disk (file://, no server). Rebuild by hand:  python bench/train_log_html.py <out dir>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>__TITLE__</title>
<style>
.viz-root{color-scheme:light;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e7e7e7;
 --series-1:#257de0;--series-2:#f47230;--warn:#b05a00}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;
 --text-secondary:#9c9c9c;--grid:#303030;--series-1:#338ced;--series-2:#e76624;--warn:#f2a600}}
body{margin:0;background:var(--surface-1);color:var(--text-primary);font:14px/1.4 system-ui,Helvetica,Arial,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:20px}
h1{font-size:19px;margin:0 0 4px} .sub{color:var(--text-secondary);font-size:12.5px}
.tiles{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:16px 0}
.tile{border:1px solid var(--grid);border-radius:8px;padding:10px 12px}
.tile .k{color:var(--text-secondary);font-size:12px} .tile .v{font-size:20px;font-weight:600;margin-top:2px}
.bar{height:6px;border-radius:3px;background:var(--grid);margin-top:8px;overflow:hidden}
.bar>div{height:100%;background:var(--series-1)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.card{border:1px solid var(--grid);border-radius:8px;padding:10px 12px 6px;position:relative}
.card h2{font-size:13.5px;margin:0} .card .note{color:var(--text-secondary);font-size:11.5px;min-height:15px}
.legend{font-size:11.5px;color:var(--text-secondary)} .sw{display:inline-block;width:14px;height:2px;
 vertical-align:middle;margin:0 4px 0 8px}
svg{display:block;width:100%;height:auto;overflow:visible} svg text{fill:var(--text-secondary);font-size:10px}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);
 border-radius:6px;padding:4px 7px;font-size:11.5px;box-shadow:0 2px 6px rgba(0,0,0,.12);display:none;white-space:nowrap}
.stale{color:var(--warn);font-weight:600}
details{margin-top:16px} table{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
td,th{padding:3px 10px;border-bottom:1px solid var(--grid);text-align:right}
</style></head>
<body class="viz-root"><div class="wrap">
<h1>__TITLE__</h1>
<div class="sub" id="cfg"></div>
<div class="sub" id="upd"></div>
<div class="tiles" id="tiles"></div>
<div class="grid" id="charts"></div>
<details><summary>Table (last 30 log lines)</summary><div id="table"></div></details>
</div>
<script>
const CFG = __CONFIG__;
const LOG = __LOG__;
const GENERATED = __GENERATED__;
const rows = LOG.filter(r => r.loss !== undefined);
const first = LOG.find(r => r.image_tokens !== undefined) || {};
const total = (rows.length && rows[rows.length - 1].steps_total) || CFG.steps || 0;
const last = rows[rows.length - 1] || {};
const fmt = (v, d = 3) => v === null || v === undefined || Number.isNaN(v) ? "–" :
  (Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(d));
const hms = s => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);
  return h ? `${h} h ${m} min` : `${m} min`; };
// seconds per step from consecutive log lines
const sps = rows.map((r, i) => i === 0 ? null : (r.sec - rows[i - 1].sec) / (r.step - rows[i - 1].step));
const recent = sps.filter(v => v !== null).slice(-10);
const spsNow = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : null;
const done = last.step !== undefined ? last.step + 1 : 0;
const ml = CFG.map_lora;
document.getElementById("cfg").textContent =
  `rank ${CFG.rank} · lr ${CFG.lr} · effective batch ${CFG.accum} (1 × ${CFG.accum} accumulation) · ${total} steps · ` +
  `R weight ×${CFG.r_weight} · ${CFG.n_samples} samples` +
  (ml ? ` · gated map LoRA (${ml.gate}) · attention ${ml.attn ? ml.attn.mode + (ml.attn.kernel ? ", split kernel" : ", masked kernel") : ml.mask}` : " · plain LoRA");
const age = (Date.now() / 1000 - GENERATED);
document.getElementById("upd").innerHTML = `page written ${new Date(GENERATED * 1000).toLocaleString()} · reloads every 30 s` +
  (age > 900 && done < total ? ` · <span class="stale">no new log line for ${hms(age)}: is the run still going?</span>` : "");
const tiles = [
  ["step", `${done} / ${total}`, total ? done / total : null],
  ["loss (mean, last window)", fmt(last.loss_mean, 4)],
  ["s / step (last 10 windows)", fmt(spsNow, 1)],
  ["elapsed", last.sec !== undefined ? hms(last.sec) : "–"],
  ["ETA", spsNow && total ? hms((total - done) * spsNow) : "–"],
  ["peak GPU", (last.peak_gpu_gb ?? first.peak_gpu_gb) != null ? fmt(last.peak_gpu_gb ?? first.peak_gpu_gb, 1) + " GB" : "–"],
];
document.getElementById("tiles").innerHTML = tiles.map(([k, v, f]) =>
  `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div>` +
  (f != null ? `<div class="bar"><div style="width:${(100 * f).toFixed(1)}%"></div></div>` : "") + `</div>`).join("");

const W = 340, H = 170, L = 44, R = 10, T = 8, B = 24;
function chart(title, note, series, opts = {}) {
  const card = document.createElement("div"); card.className = "card";
  const pts = series.flatMap(s => s.data.filter(p => p[1] !== null && p[1] !== undefined && isFinite(p[1])));
  const leg = series.length > 1 ? `<div class="legend">${series.map(s =>
    `<span class="sw" style="background:${s.color};${s.dash ? "height:0;border-top:2px dashed " + s.color : ""}"></span>${s.name}`).join("")}</div>` : "";
  card.innerHTML = `<h2>${title}</h2><div class="note">${note}</div>${leg}`;
  if (!pts.length) { card.innerHTML += `<div class="note">no data yet</div>`; return card; }
  let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
  let y0 = opts.zero ? 0 : Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
  if (opts.ref !== undefined) { y0 = Math.min(y0, opts.ref); y1 = Math.max(y1, opts.ref); }
  if (x1 === x0) x1 = x0 + 1; if (y1 === y0) { y1 = y0 + (Math.abs(y0) || 1) * 0.1; y0 = opts.zero ? 0 : y0 - (y1 - y0); }
  const pad = (y1 - y0) * 0.06; y1 += pad; if (!opts.zero) y0 -= pad;
  const sx = x => L + (x - x0) / (x1 - x0) * (W - L - R), sy = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  let g = "";
  const rng = y1 - y0, tickDec = rng >= 30 ? 0 : rng >= 3 ? 1 : rng >= 0.3 ? 2 : rng >= 0.03 ? 3 : 4;
  for (let i = 0; i <= 3; i++) { const y = y0 + (y1 - y0) * i / 3;
    g += `<line x1="${L}" x2="${W - R}" y1="${sy(y)}" y2="${sy(y)}" stroke="var(--grid)" stroke-width="1"/>` +
         `<text x="${L - 6}" y="${sy(y) + 3}" text-anchor="end">${y.toFixed(tickDec)}</text>`; }
  g += `<text x="${L}" y="${H - 6}">${x0}</text><text x="${W - R}" y="${H - 6}" text-anchor="end">step ${x1}</text>`;
  if (opts.ref !== undefined) g += `<line x1="${L}" x2="${W - R}" y1="${sy(opts.ref)}" y2="${sy(opts.ref)}" stroke="var(--text-secondary)" stroke-dasharray="3 3" stroke-width="1"/>` +
    `<text x="${L + 4}" y="${sy(opts.ref) - 3}">${opts.refLabel}</text>`;
  for (const s of series) {
    const d = s.data.filter(p => p[1] !== null && p[1] !== undefined && isFinite(p[1]));
    if (s.dots) g += d.map(p => `<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="1.6" fill="${s.color}" opacity=".35"/>`).join("");
    else if (d.length === 1) g += `<circle cx="${sx(d[0][0])}" cy="${sy(d[0][1])}" r="4" fill="${s.color}"/>`;
    else g += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" ${s.dash ? 'stroke-dasharray="5 3"' : ""} points="${d.map(p => sx(p[0]) + "," + sy(p[1])).join(" ")}"/>`;
  }
  g += `<line class="xh" x1="0" x2="0" y1="${T}" y2="${H - B}" stroke="var(--text-secondary)" stroke-width="1" visibility="hidden"/>`;
  g += `<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/>`;
  card.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">${g}</svg><div class="tip"></div>`);
  const svg = card.querySelector("svg"), tip = card.querySelector(".tip"), xh = svg.querySelector(".xh");
  svg.addEventListener("mousemove", e => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * W;
    const step = x0 + (x - L) / (W - L - R) * (x1 - x0);
    const near = series.map(s => { const d = s.data.filter(p => p[1] !== null && p[1] !== undefined);
      return [s, d.reduce((a, p) => Math.abs(p[0] - step) < Math.abs(a[0] - step) ? p : a, d[0])]; }).filter(n => n[1]);
    if (!near.length) return;
    const st = near[0][1][0]; xh.setAttribute("x1", sx(st)); xh.setAttribute("x2", sx(st)); xh.setAttribute("visibility", "visible");
    tip.innerHTML = `step ${st}<br>` + near.map(([s, p]) => `<span class="sw" style="background:${s.color};${s.dots ? "width:5px;height:5px;border-radius:50%" : ""}"></span>${s.name}: ${fmt(p[1], 4)}`).join("<br>");
    tip.style.display = "block";
    const cb = card.getBoundingClientRect(); let left = e.clientX - cb.left + 12; if (left > cb.width - 150) left -= 170;
    tip.style.left = left + "px"; tip.style.top = (e.clientY - cb.top + 10) + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); });
  return card;
}
const C1 = "var(--series-1)", C2 = "var(--series-2)";
const P = k => rows.map(r => [r.step, r[k] ?? null]);
const box = document.getElementById("charts");
box.append(
  chart("Loss", "weighted MSE (×3 in R); the per-step loss swings with σ, so read the mean",
        [{name: "mean since last line", color: C1, data: P("loss_mean")}, {name: "single step", color: C2, data: P("loss"), dots: true}]),
  chart("Gradient norm (before clipping)", "clipped at 1.0; many clipped steps = steps too large",
        [{name: "mean", color: C1, data: P("grad_norm_mean")}, {name: "max", color: C2, data: P("grad_norm_max"), dash: true}],
        {zero: true, ref: 1.0, refLabel: "clip 1.0"}),
  chart("LoRA B norm", "starts at 0 (B is zero-initialised); a flat line = the LoRA is not learning",
        [{name: "‖B‖", color: C1, data: P("lora_B_norm")}], {zero: true}),
  chart("LoRA A norm", "Gaussian init; slow drift is normal",
        [{name: "‖A‖", color: C1, data: P("lora_A_norm")}]),
  chart("Seconds per step", "from the log's clock; E1b ran ~30 s on the flash path",
        [{name: "s / step", color: C1, data: rows.map((r, i) => [r.step, sps[i]])}], {zero: true}),
  chart("Peak GPU memory (GB)", "high-water mark since the start",
        [{name: "GB", color: C1, data: P("peak_gpu_gb")}], {zero: true}),
);
const cols = ["step", "loss", "loss_mean", "grad_norm_mean", "grad_norm_max", "clipped", "lora_A_norm", "lora_B_norm", "sec", "peak_gpu_gb"];
document.getElementById("table").innerHTML = `<table><tr>${cols.map(c => `<th>${c}</th>`).join("")}</tr>` +
  rows.slice(-30).reverse().map(r => `<tr>${cols.map(c => `<td>${r[c] === undefined ? "–" : fmt(r[c], 4)}</td>`).join("")}</tr>`).join("") + `</table>`;
</script></body></html>
"""


def write(out_dir) -> Path:
    out = Path(out_dir)
    cfg = json.loads((out / "train_config.json").read_text()) if (out / "train_config.json").exists() else {}
    log = []
    if (out / "train_log.jsonl").exists():
        for line in (out / "train_log.jsonl").read_text().splitlines():
            try:
                log.append(json.loads(line))
            except json.JSONDecodeError:
                pass                                    # a line being written right now
    title = f"Training — {out.name}"
    html = (TEMPLATE.replace("__TITLE__", title)
            .replace("__CONFIG__", json.dumps(cfg).replace("</", "<\\/"))
            .replace("__LOG__", json.dumps(log).replace("</", "<\\/"))
            .replace("__GENERATED__", str(int(time.time()))))
    tmp = out / "log.html.tmp"
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out / "log.html")                       # atomic: the browser never reads half a page
    return out / "log.html"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    print(write(sys.argv[1]))
