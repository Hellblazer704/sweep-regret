"""The report as terminal text, JSON and one self-contained HTML page."""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict

from .advice import Advice, Row
from .curves import Sweep


def num(x: float) -> str:
    return "0" if x == 0 else f"{x:.2g}" if abs(x) < 100 else f"{x:.0f}"


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def between(r: Row) -> str:
    return f"{pct(r.saved_low)} to {pct(r.saved_high)}"


def headline_rows(a: Advice) -> list[tuple[str, Row]]:
    out = [("Optuna's default", a.default)]
    if a.yours is not None and a.yours is not a.default:
        out.append(("Your rule", a.yours))
    out.append(("Suggested", a.pick))
    return out


def text(sweep: Sweep, a: Advice) -> str:
    better = "lower" if sweep.mode == "min" else "higher"
    lines = [
        f"{a.n} runs with a result, up to {len(sweep.steps)} reports each. {sweep.metric}, "
        f"{better} is better.",
        f"Best run: {a.best_run} ({a.best_score:.5g})",
        *(f"Note: {note}" for note in sweep.notes),
        "",
        f"{'':18}{'compute':>9}{'misses the':>12}{'expected':>11}{'your best run':>15}",
        f"{'':18}{'saved':>9}{'best run':>12}{'loss':>11}{'missed*':>15}",
    ]
    for name, r in headline_rows(a):
        lines.append(
            f"{name:18}{pct(r.saved):>9}{pct(r.killed):>12}{num(r.loss):>11}{pct(r.this_sweep):>15}"
        )
    lines += [""]
    for name, r in headline_rows(a):
        lines.append(f"{name + ':':18}{r.rule}")
    lines += [
        "",
        f"Saving the same {pct(a.pick.saved)} by just running fewer configurations would lose "
        f"{num(a.pick.dull)}.",
        "* Share of arrival orders in which this rule would have cost you your best run.",
        "",
        "In Optuna:",
        "  " + a.pick.rule.optuna().replace("\n", "\n  "),
    ]
    lines += [
        "",
        f"One sweep can differ: 8 of 10 replays of the suggested rule saved {between(a.pick)}.",
        CAUTION,
    ]
    for note in a.notes[len(sweep.notes) :]:
        lines += ["", f"Note: {note}"]
    return "\n".join(lines)


def as_json(sweep: Sweep, a: Advice) -> str:
    def row(r: Row) -> dict[str, object]:
        d = {k: v for k, v in asdict(r).items() if k != "rule"}
        return {"rule": str(r.rule), "spec": r.rule.spec(), **d}

    return json.dumps(
        {
            "metric": sweep.metric,
            "mode": sweep.mode,
            "runs": a.n,
            "best_run": a.best_run,
            "best_score": a.best_score,
            "allowed_loss": a.allowed,
            "different_winners": a.winners,
            "slow_starters": a.slow_starters,
            "suggested": {**row(a.pick), "optuna": a.pick.rule.optuna()},
            "optuna_default": row(a.default),
            "yours": row(a.yours) if a.yours else None,
            "rules": [row(r) for r in a.rows],
            "notes": a.notes,
        },
        indent=1,
    )


CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#666;--line:#e4e4e4;--dot:#b9b9b9;
--s1:#257de0;--s2:#f47230;--s3:#00b894}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;
--soft:#9c9c9c;--line:#333;--dot:#5c5c5c;--s1:#338ced;--s2:#e76624;--s3:#00a888}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:860px;
margin:32px auto;padding:0 16px}h1{font-size:24px;line-height:1.25;margin:0 0 6px}
h2{font-size:16px;margin:30px 0 8px}
p{margin:6px 0}
.warn{border-left:3px solid var(--s2);padding-left:10px}
.soft{color:var(--soft)}svg{width:100%;height:auto;display:block}
svg text{fill:var(--soft);font-size:12px}svg text.lab{fill:var(--ink);font-size:13px;
paint-order:stroke;stroke:var(--bg);stroke-width:4px}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;font-weight:400}
th{color:var(--soft)}td:first-child,th:first-child{text-align:left}
pre{border:1px solid var(--line);border-radius:6px;padding:12px;overflow-x:auto}
circle.hit{fill:transparent;cursor:default}
#tip{position:fixed;pointer-events:none;background:var(--bg);border:1px solid var(--line);
border-radius:6px;padding:6px 10px;font-size:13px;display:none;max-width:300px}
.key{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:6px}
"""

JS = """
const t=document.getElementById('tip');
document.querySelectorAll('.hit').forEach(c=>{
 const show=(x,y)=>{t.textContent=c.dataset.t;t.style.display='block';
  t.style.left=Math.min(x+14,innerWidth-t.offsetWidth-8)+'px';t.style.top=(y+14)+'px'};
 c.addEventListener('pointermove',e=>show(e.clientX,e.clientY));
 c.addEventListener('focus',()=>{const b=c.getBoundingClientRect();show(b.x,b.y)});
 for(const e of ['pointerleave','blur'])c.addEventListener(e,()=>t.style.display='none')});
"""


def _chart(a: Advice) -> str:
    w, h, left, bottom, top, right = 820, 380, 56, 44, 16, 20
    most = max(r.killed for r in a.rows)
    gap = next(g for g in (0.02, 0.05, 0.1, 0.2, 0.25) if 5 * g >= most or g == 0.25)
    ticks = max(1, math.ceil(most / gap - 1e-9))
    top_y = ticks * gap

    def x(v: float) -> float:
        return left + max(v, 0.0) * (w - left - right)

    def y(v: float) -> float:
        return h - bottom - v / top_y * (h - bottom - top)

    out = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Compute saved against the chance of '
        'missing the best run, one dot per rule">'
    ]
    for i in range(ticks + 1):
        v = top_y * i / ticks
        out.append(
            f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            f'stroke="var(--line)"/><text x="{left - 8}" y="{y(v) + 4:.1f}" '
            f'text-anchor="end">{pct(v)}</text>'
        )
    for i in range(6):
        out.append(
            f'<text x="{x(i / 5):.1f}" y="{h - bottom + 18}" text-anchor="middle">{20 * i}%</text>'
        )
    out.append(
        f'<text x="{(left + w - right) / 2}" y="{h - 6}" text-anchor="middle">Compute saved</text>'
    )
    special = {id(r): (name, c) for (name, r), c in zip(headline_rows(a), _colours(a), strict=True)}
    for r in a.rows:
        if id(r) not in special:
            out.append(
                f'<circle cx="{x(r.saved):.1f}" cy="{y(r.killed):.1f}" r="4" fill="var(--dot)" '
                'stroke="var(--bg)" stroke-width="1"/>'
            )
    for r in a.rows:
        if id(r) in special:
            name, colour = special[id(r)]
            flip = r.saved > 0.7
            out.append(
                f'<circle cx="{x(r.saved):.1f}" cy="{y(r.killed):.1f}" r="7" fill="var({colour})" '
                f'stroke="var(--bg)" stroke-width="2"/><text class="lab" '
                f'x="{x(r.saved) + (-12 if flip else 12):.1f}" y="{y(r.killed) - 8:.1f}" '
                f'text-anchor="{"end" if flip else "start"}">{html.escape(name)}</text>'
            )
    for r in a.rows:
        tip = (
            f"{r.rule}: saves {pct(r.saved)}, misses the best run {pct(r.killed)}, "
            f"expected loss {num(r.loss)}"
        )
        focus = ' tabindex="0"' if id(r) in special else ""
        out.append(
            f'<circle class="hit"{focus} cx="{x(r.saved):.1f}" cy="{y(r.killed):.1f}" r="11" '
            f'data-t="{html.escape(tip)}"/>'
        )
    return "".join(out) + "</svg>"


def _colours(a: Advice) -> list[str]:
    return ["--s2", "--s1"] if len(headline_rows(a)) == 2 else ["--s2", "--s3", "--s1"]


# The worst of the 29 kept-aside sweeps in bench/results/heldout.csv.
CAUTION = (
    "The chance of missing the best run is an estimate and can be far too low: in our tests the "
    "worst case was 6% promised, 35% missed."
)


def as_html(sweep: Sweep, a: Advice) -> str:
    e = html.escape
    d = a.default
    head = (
        f"Optuna's default rule would have cost you your best run in {pct(d.this_sweep)} of "
        "arrival orders"
        if d.this_sweep
        else "Optuna's default rule would have kept your best run"
    )
    body = "".join(
        f'<tr><td><span class="key" style="background:var({c})"></span>{e(name)}: {e(str(r.rule))}'
        f"</td><td>{pct(r.saved)}</td><td>{pct(r.killed)}</td><td>{num(r.loss)}</td>"
        f"<td>{pct(r.this_sweep)}</td></tr>"
        for (name, r), c in zip(headline_rows(a), _colours(a), strict=True)
    )
    every = "".join(
        f"<tr><td>{e(str(r.rule))}</td><td>{pct(r.saved)}</td><td>{r.speedup:.1f}x</td>"
        f"<td>{pct(r.killed)}</td><td>{num(r.loss)}</td><td>{num(r.dull)}</td></tr>"
        for r in sorted(a.rows, key=lambda r: -r.saved)
    )
    first = "".join(f'<p class="warn">{e(n)}</p>' for n in sweep.notes)
    notes = "".join(f"<p>{e(n)}</p>" for n in a.notes[len(sweep.notes) :])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sweep regret: {e(sweep.metric)}</title><style>{CSS}</style></head><body>
<h1>{e(head)}</h1>
<p class="soft">{a.n} runs, {e(sweep.metric)}. Best run: {e(a.best_run)} ({a.best_score:.5g}).</p>
{first}
<h2>What each stopping rule saves, and how often it misses the best run</h2>
{_chart(a)}
<div class="wrap"><table><tr><th>Rule</th><th>Compute saved</th><th>Misses the best run</th>
<th>Expected loss</th><th>Your best run missed</th></tr>{body}</table></div>
<p class="soft">The first three figures are for a new sweep like this one. The chances and losses
come from random halves of your runs and from 19 public sweeps. The last column replays all your
runs in 200 random arrival orders. One sweep can differ: 8 of 10 replays of the suggested rule saved
{between(a.pick)}.</p>
<p>{CAUTION}</p>
<h2>Use the suggested rule in Optuna</h2><pre>{e(a.pick.rule.optuna())}</pre>
<p>Saving the same compute by running fewer configurations would lose {num(a.pick.dull)}, against
{num(a.pick.loss)} with this rule.</p>
{"<h2>Notes</h2>" + notes if notes else ""}
<details><summary><h2 style="display:inline">All {len(a.rows)} rules</h2></summary>
<div class="wrap"><table><tr><th>Rule</th><th>Compute saved</th><th>Faster by</th>
<th>Misses the best run</th><th>Expected loss</th><th>Loss from fewer runs instead</th></tr>
{every}</table></div></details>
<div id="tip" role="status"></div><script>{JS}</script></body></html>
"""
