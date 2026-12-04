"""Live view of an E1b training run: redraws the loss curve from train_log.jsonl every
--every seconds into <dir>/live.png and <dir>/live.html (the page reloads itself, so it stays
current in any browser; no server needed).

    python bench/e1b_watch.py /data/lora/e1b            # beside the trainer, in the container
    # then open F:\\regionflow-data\\lora\\e1b\\live.html in a Windows browser
    python bench/e1b_watch.py /data/lora/e1b --once     # one redraw and exit

Shown: per-log-line mean loss (thin), a smoothed curve (exponential moving average over ~200
steps), steps done / total, seconds per step, estimated time left. Flow-matching loss on
rendered pairs falls only a little and stays noisy; what matters is a gentle downward trend and
no blow-up (NaN or a jump to many times its starting level).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from pathlib import Path


def read_log(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:            # a line being written right now
            pass
    return rows


def ema(values, alpha):
    out, m = [], None
    for v in values:
        m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(m)
    return out


TOTAL = None   # set from --total for logs written before the trainer recorded steps_total


def summary(rows):
    """steps done, total, s/step, eta seconds, last smoothed loss, warnings."""
    if not rows:
        return None
    steps = [r["step"] for r in rows]
    loss = [r.get("loss_mean", r["loss"]) for r in rows]
    total = rows[-1].get("steps_total") or TOTAL
    sps = rows[-1]["sec"] / max(1, steps[-1]) if steps[-1] > 0 else None
    eta = (total - 1 - steps[-1]) * sps if (total and sps) else None
    sm = ema(loss, 0.05)
    warn = []
    if any(not math.isfinite(v) for v in loss):
        warn.append("NaN / inf loss")
    elif len(sm) > 20 and sm[-1] > 3 * min(sm[:10]):
        warn.append("smoothed loss above 3x its starting level")
    return {"step": steps[-1], "total": total, "sps": sps, "eta": eta, "smooth": sm[-1],
            "first_smooth": sm[0], "warn": warn}


def draw(d: Path, rows):
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    steps = [r["step"] for r in rows]
    loss = [r.get("loss_mean", r["loss"]) for r in rows]
    s = summary(rows)
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=110)
    ax.plot(steps, loss, color="#9db4d6", lw=0.8, label="loss (mean per log line)")
    ax.plot(steps, ema(loss, 0.05), color="#1f4e9c", lw=2.2, label="smoothed")
    if s and s["total"]:
        ax.set_xlim(0, s["total"])
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("weighted flow-matching loss")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", frameon=False)
    title = "E1b LoRA training"
    if s:
        title += f" — step {s['step'] + 1}/{s['total'] or '?'}"
        if s["eta"] is not None:
            title += f", {s['sps']:.1f} s/step, ~{datetime.timedelta(seconds=int(s['eta']))} left"
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    tmp = d / "live.tmp.png"
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(d / "live.png")                 # atomic: the page never sees a half PNG


def page(d: Path, rows, every):
    s = summary(rows)
    now = datetime.datetime.now().strftime("%H:%M:%S")
    if s is None:
        info = "waiting for the first log line…"
    else:
        info = (f"step {s['step'] + 1} / {s['total'] or '?'} · smoothed loss {s['smooth']:.4f} "
                f"(started {s['first_smooth']:.4f})")
        if s["eta"] is not None:
            info += f" · {s['sps']:.1f} s/step · about {datetime.timedelta(seconds=int(s['eta']))} left"
    warn = "".join(f'<p class="warn">⚠ {w}</p>' for w in (s["warn"] if s else []))
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{every}"><title>E1b training</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}}
img{{max-width:100%;border:1px solid #ddd;background:#fff}}.warn{{color:#b00;font-weight:600}}
.small{{color:#777;font-size:12px}}</style></head><body>
<h2>E1b LoRA training — live</h2><p>{info}</p>{warn}
<img src="live.png?t={int(time.time())}" alt="loss curve">
<p class="small">redrawn {now}; this page reloads every {every} s</p></body></html>"""
    tmp = d / "live.tmp.html"
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(d / "live.html")


def self_test():
    import tempfile  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        log = d / "train_log.jsonl"
        rows = [{"step": i, "loss": 0.3, "loss_mean": 0.3 - 0.00005 * i, "n": 10,
                 "steps_total": 3000, "sec": 3.0 * i} for i in range(0, 1001, 10)]
        log.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"step": 10')  # torn line
        got = read_log(log)
        assert len(got) == len(rows)
        s = summary(got)
        assert s["step"] == 1000 and s["total"] == 3000 and abs(s["sps"] - 3.0) < 1e-9
        assert abs(s["eta"] - 1999 * 3.0) < 1e-6 and not s["warn"]
        assert summary([{"step": 0, "loss": float("nan"), "sec": 1}])["warn"] == ["NaN / inf loss"]
        old = [{"step": 0, "loss": 0.2, "sec": 1}]                     # pre-change log lines
        assert summary(old)["total"] is None and summary(old)["eta"] is None
        draw(d, got)
        page(d, got, 30)
        assert (d / "live.png").stat().st_size > 1000 and "step 1001 / 3000" in (d / "live.html").read_text()
    print("SELF-TEST OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", help="the trainer's --out folder (holds train_log.jsonl)")
    ap.add_argument("--every", type=int, default=30, help="seconds between redraws")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--total", type=int, default=None,
                    help="total steps, for logs from before the trainer wrote steps_total")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.dir:
        ap.error("give the trainer's --out folder")
    global TOTAL
    TOTAL = a.total
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    print(f"watching {d / 'train_log.jsonl'}; open {d / 'live.html'} in a browser (Ctrl-C to stop)")
    while True:
        rows = read_log(d / "train_log.jsonl")
        if rows:
            draw(d, rows)
        page(d, rows, a.every)
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
