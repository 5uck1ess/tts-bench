"""Homepage chart: naturalness (NAQ) against word error rate, with the Pareto frontier.

publish.py passes in the aggregates its Scores page shows, so the two pages cannot disagree.
This module only turns those points into HTML; assets/pareto.js draws the chart and recomputes
the frontier when the reader switches between local, hosted and both.
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

from report import guide, segmented

SCRIPT_PATH = Path(__file__).parent / "assets" / "pareto.js"

# The default view: the dense, high-quality corner. The page states these limits, how many
# models they leave out, and names any frontier model outside them.
FOCUS = {"naq": 80, "wer": 8.5}


def format_naq(value):
    """Match JS toFixed(1) on the four-decimal value shared by both charts."""
    return str(Decimal.from_float(round(float(value), 4)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def dominates(q, p):
    """q is at least as good as p on both axes and better on one."""
    return (q["naq"] >= p["naq"] and q["wer"] <= p["wer"]
            and (q["naq"] > p["naq"] or q["wer"] < p["wer"]))


def frontier(points):
    """Points no other point beats on both axes, best NAQ first."""
    return sorted((p for p in points if not any(dominates(q, p) for q in points)),
                  key=lambda p: (-p["naq"], p["wer"]))


# Chart rules only; tokens, .seg, .key, .legend and panels come from assets/site.css.
STYLE = """<style>
#pareto{background:var(--panel);border:1px solid var(--border);border-radius:var(--r-panel);margin-bottom:1rem;
 display:grid;grid-template-columns:minmax(0,1fr) 300px;overflow:hidden}
#pareto:not(.ready){display:none}
.pf-main{padding:.9rem 1rem .8rem;min-width:0}
.pf-bar{display:flex;flex-wrap:wrap;gap:.5rem .8rem;align-items:center;margin-bottom:.6rem}
.pf-find{width:11rem;margin-left:auto}
.pf-plot{position:relative;touch-action:pan-y}
.pf-plot svg{display:block;max-width:100%;font-family:system-ui,"Segoe UI",sans-serif}
.pf-g0{stop-color:var(--good);stop-opacity:.22}.pf-g1{stop-color:var(--good);stop-opacity:0}
.pf-axis line{stroke:var(--border);stroke-width:1}
.pf-axis text{fill:var(--muted);font-size:12.5px;font-variant-numeric:tabular-nums}
.pf-title{fill:var(--text);font-size:13.5px;font-weight:600}
.pf-better rect{fill:var(--good)}.pf-better text{fill:var(--on-good);font-size:14px;font-weight:700}
.pf-main .key.line{border-top:2px dashed var(--text);width:26px}
.pf-line{fill:none;stroke:var(--text);stroke-width:2.5;stroke-dasharray:5 6;stroke-linecap:round;opacity:.85}
.pf-dot{fill:var(--local);stroke:var(--mark-edge);stroke-width:1.5}
.pf-dot.hosted{fill:var(--hosted)}
.pf-dot:not(.front):not(.selected){fill-opacity:.72}
.pf-dot.front{stroke:var(--text);stroke-width:2.25;outline:none}
.pf-dot.front:focus-visible{stroke:var(--accent);stroke-width:5}
.pf-ring{fill:none;stroke:var(--text);stroke-width:2.5}
.pf-labels line{stroke:var(--local);stroke-width:1.5}
.pf-labels line.hosted{stroke:var(--hosted)}
.pf-names text{fill:var(--text);font-weight:650;paint-order:stroke;stroke:var(--panel);cursor:pointer;
 stroke-width:4px;stroke-linejoin:round}
.pf-hover{pointer-events:none}
.pf-tip{position:absolute;pointer-events:none;background:var(--text);color:var(--bg);border-radius:7px;
 padding:.45rem .65rem;font-size:.85rem;line-height:1.35;white-space:nowrap;z-index:2}
.pf-tip[hidden]{display:none}.pf-tip>*{display:block}
.pf-note{margin:.5rem 0 0;color:var(--muted);font-size:.88rem;line-height:1.45}
.pf-link{background:none;border:0;padding:0;color:var(--accent);font:inherit;cursor:pointer;text-decoration:underline}
.pf-side{border-left:1px solid var(--border);padding:1rem;font-size:.92rem;min-width:0}
.pf-d-head{display:flex;align-items:center;gap:.55rem}
.pf-d-head h2{margin:0;font-size:1.1rem;overflow-wrap:anywhere}
.pf-status{margin:.3rem 0 .7rem;color:var(--muted);font-size:.86rem;line-height:1.4}
.pf-status.on{color:var(--good)}
.pf-big{display:grid;grid-template-columns:repeat(3,auto);justify-content:space-between;margin-bottom:.7rem}
.pf-big b{display:block;font-size:1.35rem;font-variant-numeric:tabular-nums;line-height:1.2}
.pf-big span{color:var(--muted);font-size:.8rem}
.pf-detail dl{display:grid;grid-template-columns:auto 1fr;gap:.2rem .8rem;margin:0 0 .7rem;font-size:.86rem}
.pf-detail dt{color:var(--muted)}.pf-detail dd{margin:0;overflow-wrap:anywhere}
.pf-detail audio{width:100%;height:34px}
.pf-links{display:flex;gap:1rem;margin:.5rem 0 0}
.pf-side h3{font-size:.92rem;margin:1rem 0 .3rem;padding-top:.9rem;border-top:1px solid var(--border)}
.pf-list{list-style:none;margin:0 -.4rem;padding:0}
.pf-list button{width:100%;display:grid;grid-template-columns:12px minmax(0,1fr) 2.3rem 3.5rem;gap:.5rem;
 align-items:center;background:none;border:0;border-radius:6px;color:var(--text);font:inherit;
 font-size:.87rem;text-align:left;padding:.32rem .4rem;cursor:pointer}
.pf-list button:hover,.pf-list button.active{background:var(--hover)}
.pf-list button.active{background:var(--raised)}
.pf-list .active .pf-n{font-weight:650}
.pf-v{text-align:right;font-variant-numeric:tabular-nums}
.pf-data .table-scroll{max-height:28rem;overflow:auto}
@media(max-width:980px){#pareto{grid-template-columns:1fr}
 .pf-side{border-left:0;border-top:1px solid var(--border)}}
@media(max-width:760px){.pf-main{padding:.7rem .6rem}.pf-bar .seg{width:100%}
 .pf-find{flex:1 0 100%;width:100%;margin:0}}
</style>"""


def _table(points):
    top = {p["id"] for p in frontier(points)}
    rows = "".join(
        f'<tr><td>{escape(p["name"])}</td><td>{"Hosted API" if p["src"] == "hosted" else "Local"}</td>'
        f'<td class="num">{format_naq(p["naq"])}</td><td class="num">{p["wer"]:.2f}%</td>'
        f'<td>{"<span class=yes>Yes</span>" if p["id"] in top else ""}</td></tr>'
        for p in sorted(points, key=lambda p: (-p["naq"], p["wer"])))
    return ('<div class="table-scroll"><table><thead><tr><th>Model</th><th>Type</th>'
            '<th class="num">NAQ</th><th class="num">Word error rate</th><th>On combined frontier</th>'
            f'</tr></thead><tbody>{rows}</tbody></table></div>')


def render(points, missing=()):
    """The chart, its explanation and a plain table. `points` are dicts with id, name, src
    ("local"/"hosted"), naq (0-100), wer (percent) and the optional detail-panel fields;
    `missing` names board models without both scores."""
    if not points:
        return '<p class="muted">No scored models yet.</p>'
    # "<" escaped so a name can never close the script element.
    data = json.dumps({"focus": FOCUS, "points": points}, ensure_ascii=False,
                      allow_nan=False).replace("<", "\\u003c")
    names = "".join(f'<option value="{escape(p["name"])}">'
                    for p in sorted(points, key=lambda p: p["name"].lower()))
    left_out = (f' Not plotted, because a score is missing: {escape(", ".join(sorted(missing)))}.'
                if missing else "")
    explain = guide(f"""<strong>NAQ</strong> estimates how human the delivery sounds on a 0–100 scale.
Higher scores indicate more natural speech. NAQ averages five takes on each of four English prompts. The player gives one example. WER uses the original benchmark clips. <strong>Word error rate</strong> is how much of the text a speech recognizer gets
wrong when it transcribes the clips. A model is on the <strong>frontier</strong> if no other model in the selected group
improves one score without making the other worse. Local models have different licenses.</p>
<p>These are the default-voice averages from the <a href="scores.html">Scores</a> page. The prompt set is
small, so word error rate catches failures better than it ranks clean models: treat gaps of a few points as
ties, and listen before you choose. Speed, price, license and cloning are not part of the
frontier.{left_out}""", "How to read this chart")
    return f"""<section id="pareto" aria-label="Naturalness and accuracy chart">
<div class="pf-main">
<div class="pf-bar">
{segmented("Which models", "source", [("both", "Both"), ("local", "Local"), ("hosted", "Hosted")])}
{segmented("Chart range", "view", [("focus", "Best region"), ("all", "All models")])}
<input class="field pf-find" type="search" list="pf-names" placeholder="Find a model" aria-label="Find a model">
<datalist id="pf-names">{names}</datalist>
</div>
<div class="legend"><span><i class="key local"></i>Local</span>
<span><i class="key hosted"></i>Hosted API</span>
<span><i class="key line"></i>Pareto frontier</span></div>
<div class="pf-plot"><div class="pf-tip" hidden></div></div>
<p class="pf-note" aria-live="polite"></p>
</div>
<aside class="pf-side"><div class="pf-detail" aria-live="polite"></div>
<h3>On the frontier <span class="muted">(NAQ, word errors)</span></h3><ol class="pf-list"></ol></aside>
</section>
<noscript><p>The chart needs JavaScript. The table below has the same scores.</p></noscript>
{explain}
<details class="panel pf-data"><summary>Chart data as a table</summary>{_table(points)}</details>
<script type="application/json" id="pareto-data">{data}</script>
<script>
{SCRIPT_PATH.read_text(encoding="utf-8")}</script>"""
