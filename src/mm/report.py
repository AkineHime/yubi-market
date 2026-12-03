"""Self-contained HTML report (no server, no external assets): the data is embedded
as JSON and drawn as inline SVG by a small script, with hover tooltips, light/dark
themes and a table view for every chart."""

from __future__ import annotations

import html
import json

AGENT_LABEL = {"adaptive": "Adaptive (ours)", "naive_as": "Plain A-S", "fixed": "Fixed spread"}
SCEN_ORDER = ["unseen_random", "calm", "trending", "toxic", "jumpy", "flash_crash",
              "regime_mix", "spoofing", "thin_book"]

CSS = """
:root{color-scheme:light;--bg:#f7f7f5;--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e3;
--axis:#bdbdb8;--border:#e3e3df;--s1:#257de0;--s2:#f47230;--s3:#00b894;--good:#008a17;--bad:#d03b3b}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#121212;
--surface:#191919;--text:#efefef;--text2:#9c9c9c;--grid:#2a2a2a;--axis:#4a4a4a;--border:#2c2c2c;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#0aac23;--bad:#eb6263}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#121212;--surface:#191919;--text:#efefef;--text2:#9c9c9c;
--grid:#2a2a2a;--axis:#4a4a4a;--border:#2c2c2c;--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#0aac23;--bad:#eb6263}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:18px;margin:40px 0 4px}
.sub{color:var(--text2);margin:0 0 20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:20px 0}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--text2);font-size:13px}.tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .n{color:var(--text2);font-size:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px;margin-top:12px;position:relative}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--text2);margin-bottom:8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text2);font-size:11px;font-variant-numeric:tabular-nums}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;min-width:150px;z-index:5}
.tip b{display:block;margin-bottom:4px;color:var(--text)}.tip div{display:flex;justify-content:space-between;gap:12px}
details{margin-top:8px}summary{cursor:pointer;color:var(--text2);font-size:13px}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;margin-top:8px}
th,td{padding:6px 8px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{color:var(--text2);font-weight:500}
.ok{color:var(--good)}.bad{color:var(--bad)}
.grid2{display:grid;grid-template-columns:1fr;gap:12px}
@media(min-width:860px){.grid2{grid-template-columns:1fr 1fr}}
p.note{color:var(--text2);font-size:13px;margin:6px 0 0}
"""

JS = r"""
const R = JSON.parse(document.getElementById('data').textContent);
const AG = [['adaptive','Adaptive (ours)','--s1'],['naive_as','Plain A-S','--s2'],['fixed','Fixed spread','--s3']];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NS = 'http://www.w3.org/2000/svg';
const el = (t, a={}, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const fmt = (x, d=0) => x.toLocaleString(undefined, {maximumFractionDigits:d, minimumFractionDigits:d});
function nice(lo, hi, n=5){ const span = hi - lo || 1; const step0 = span / n; const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1,2,2.5,5,10].map(m=>m*mag).find(s => s >= step0); const a = Math.floor(lo/step)*step, b = Math.ceil(hi/step)*step;
  const t=[]; for (let v=a; v<=b+1e-9; v+=step) t.push(+v.toFixed(10)); return t; }
function legend(host){ const lg = document.createElement('div'); lg.className='legend';
  AG.forEach(([,n,c]) => { const s=document.createElement('span'); s.innerHTML=`<i style="background:var(${c})"></i>${n}`; lg.appendChild(s); });
  host.appendChild(lg); }
function tipAt(card, html, x, y){ const t = card.querySelector('.tip'); t.innerHTML = html; t.style.display='block';
  const w = card.clientWidth; t.style.left = Math.min(Math.max(8, x + 14), w - t.offsetWidth - 8) + 'px'; t.style.top = (y + 14) + 'px'; }
function hideTip(card){ card.querySelector('.tip').style.display='none'; }

function barChart(id, metric, label, digits){
  const card = document.getElementById(id); legend(card);
  const scen = R.order.filter(s => R.benchmark[s]);
  const W = 960, rowH = 46, top = 8, left = 120, right = 24, H = top + scen.length*rowH + 28;
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img', 'aria-label':label}, card);
  let lo = 0, hi = 0; scen.forEach(s => AG.forEach(([a]) => { const d = R.benchmark[s][a]; if (d){ lo = Math.min(lo, d[metric].lo); hi = Math.max(hi, d[metric].hi); }}));
  const ticks = nice(lo, hi); const x = v => left + (v - ticks[0]) / (ticks[ticks.length-1] - ticks[0]) * (W - left - right);
  ticks.forEach(t => { el('line', {x1:x(t), x2:x(t), y1:top, y2:H-24, stroke:css('--grid')}, svg);
    const tx = el('text', {x:x(t), y:H-8, 'text-anchor':'middle'}, svg); tx.textContent = fmt(t, digits && Math.abs(t)<10 ? 1 : 0); });
  el('line', {x1:x(0), x2:x(0), y1:top, y2:H-24, stroke:css('--axis')}, svg);
  scen.forEach((s, i) => {
    const y0 = top + i*rowH; const lab = el('text', {x:left-10, y:y0+rowH/2+4, 'text-anchor':'end', style:`fill:${css('--text')};font-size:12px`}, svg);
    lab.textContent = s.replace(/_/g,' ');
    AG.forEach(([a,n,c], j) => { const d = R.benchmark[s][a]; if (!d) return; const v = d[metric].mean;
      const by = y0 + 6 + j*12, bh = 10, xa = x(Math.min(0,v)), xb = x(Math.max(0,v));
      const r = el('rect', {x:xa, y:by, width:Math.max(1, xb-xa), height:bh, rx:2, fill:css(c)}, svg);
      el('line', {x1:x(d[metric].lo), x2:x(d[metric].hi), y1:by+bh/2, y2:by+bh/2, stroke:css('--text'), 'stroke-width':1, opacity:.55}, svg);
      const hit = el('rect', {x:left, y:by-1, width:W-left-right, height:bh+2, fill:'transparent'}, svg);
      hit.addEventListener('mousemove', ev => { const b = card.getBoundingClientRect();
        tipAt(card, `<b>${s.replace(/_/g,' ')} · ${n}</b><div><span>${label}</span><span>${fmt(v, digits)}</span></div>
          <div><span>95% CI</span><span>${fmt(d[metric].lo, digits)} – ${fmt(d[metric].hi, digits)}</span></div>
          <div><span>runs</span><span>${d.n}</span></div>`, ev.clientX-b.left, ev.clientY-b.top);
        r.setAttribute('opacity', 1); });
      hit.addEventListener('mouseleave', () => hideTip(card));
    });
  });
}

function lineChart(id, scen, key, label){
  const card = document.getElementById(id); legend(card);
  const S = R.showcase[scen]; const n = S.series.adaptive[key].length; const step = (S.steps-1)/(n-1);
  const W = 460, H = 220, top = 10, left = 52, right = 92, bottom = 26;
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img', 'aria-label':label}, card);
  let lo = 0, hi = 0; AG.forEach(([a]) => S.series[a][key].forEach(v => { lo = Math.min(lo, v); hi = Math.max(hi, v); }));
  const ticks = nice(lo, hi, 4); const y = v => top + (1 - (v - ticks[0]) / (ticks[ticks.length-1] - ticks[0])) * (H - top - bottom);
  const x = i => left + i/(n-1) * (W - left - right);
  ticks.forEach(t => { el('line', {x1:left, x2:W-right, y1:y(t), y2:y(t), stroke: t===0 ? css('--axis') : css('--grid')}, svg);
    const tx = el('text', {x:left-6, y:y(t)+4, 'text-anchor':'end'}, svg); tx.textContent = fmt(t); });
  [0, .5, 1].forEach(f => { const tx = el('text', {x:x(f*(n-1)), y:H-8, 'text-anchor':'middle'}, svg); tx.textContent = 'step ' + fmt(f*(S.steps-1)); });
  const ends = [];
  AG.forEach(([a,nm,c]) => { const ys = S.series[a][key];
    el('path', {d: ys.map((v,i) => (i?'L':'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1)).join(''), fill:'none', stroke:css(c), 'stroke-width':2, 'stroke-linejoin':'round'}, svg);
    ends.push([y(ys[n-1]), nm, ys[n-1]]); });
  ends.sort((p,q) => p[0]-q[0]); for (let i=1;i<ends.length;i++) if (ends[i][0]-ends[i-1][0] < 13) ends[i][0] = ends[i-1][0] + 13;
  ends.forEach(([yy, nm]) => { const t = el('text', {x:W-right+6, y:yy+4, style:`fill:${css('--text')}`}, svg); t.textContent = nm.replace(' (ours)',''); });
  const cross = el('line', {y1:top, y2:H-bottom, stroke:css('--axis'), 'stroke-dasharray':'3 3', visibility:'hidden'}, svg);
  const hit = el('rect', {x:left, y:top, width:W-left-right, height:H-top-bottom, fill:'transparent'}, svg);
  hit.addEventListener('mousemove', ev => { const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse()); const i = Math.max(0, Math.min(n-1, Math.round((p.x-left)/(W-left-right)*(n-1))));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility','visible');
    const b = card.getBoundingClientRect();
    tipAt(card, `<b>step ${fmt(i*step)}</b>` + AG.map(([a,nm]) => `<div><span>${nm}</span><span>${fmt(S.series[a][key][i])}</span></div>`).join(''), ev.clientX-b.left, ev.clientY-b.top); });
  hit.addEventListener('mouseleave', () => { cross.setAttribute('visibility','hidden'); hideTip(card); });
}

function draw(){ document.querySelectorAll('.card[data-chart]').forEach(c => { c.querySelectorAll('svg,.legend').forEach(e => e.remove()); });
  barChart('c-sharpe', 'sharpe', 'Sharpe (mean)', 1);
  barChart('c-pnl', 'pnl', 'P&L (ticks·lots)', 0);
  ['flash_crash','toxic'].forEach(s => { lineChart(`c-${s}-pnl`, s, 'pnl', 'P&L'); lineChart(`c-${s}-inv`, s, 'inventory', 'Inventory'); }); }
draw(); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
"""


def _f(x, d=0):
    return f"{x:,.{d}f}"


def _bench_table(rep) -> str:
    rows = []
    for sc in SCEN_ORDER:
        agents = rep["benchmark"].get(sc)
        if not agents:
            continue
        for a in ("adaptive", "naive_as", "fixed"):
            d = agents.get(a)
            if not d:
                continue
            rows.append(
                f"<tr><td>{html.escape(sc.replace('_', ' '))}</td><td>{AGENT_LABEL[a]}</td>"
                f"<td>{_f(d['pnl']['mean'])}</td><td>{_f(d['pnl']['lo'])} – {_f(d['pnl']['hi'])}</td>"
                f"<td>{_f(d['sharpe']['mean'], 1)}</td><td>{_f(d['max_drawdown']['mean'])}</td>"
                f"<td>{_f(d['mean_abs_inventory']['mean'], 1)}</td><td>{_f(d['edge_at_fill']['mean'], 2)}</td>"
                f"<td>{_f(d['markout_20']['mean'], 2)}</td><td>{d['n']}</td></tr>")
    return ("<div class='tw'><table><thead><tr><th>Scenario</th><th>Agent</th><th>P&amp;L</th><th>95% CI</th>"
            "<th>Sharpe</th><th>Max DD</th><th>Mean |inv|</th><th>Edge at fill</th><th>Markout 20</th><th>Runs</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def render_html(rep: dict) -> str:
    rep = dict(rep)
    rep["order"] = SCEN_ORDER
    b = rep["benchmark"]
    unseen = b.get("unseen_random", {})
    perf, inv, det = rep["performance"], rep["invariants"], rep["determinism"]
    ours = unseen.get("adaptive", {})
    tiles = [
        ("Sharpe on unseen worlds", _f(ours.get("sharpe", {}).get("mean", 0), 1),
         f"plain A-S {_f(unseen.get('naive_as', {}).get('sharpe', {}).get('mean', 0), 1)} · "
         f"fixed {_f(unseen.get('fixed', {}).get('sharpe', {}).get('mean', 0), 1)}"),
        ("Beats fixed spread (Sharpe)", f"{ours.get('sharpe_win_rate_vs_fixed', 0) * 100:.0f}%",
         f"of {ours.get('n', 0)} paired unseen worlds"),
        ("Invariant checks", _f(inv["step_checks"]),
         f"{len(inv['violations'])} violations · deterministic: {'yes' if det['identical'] else 'NO'}"),
        ("Decision latency", f"{perf['adaptive_latency_p50_us']:.0f} µs",
         f"p50 · p99 {perf['adaptive_latency_p99_us']:.0f} µs"),
    ]
    tiles_html = "".join(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div><div class='n'>{n}</div></div>"
                         for k, v, n in tiles)
    st_rows = "".join(
        f"<tr><td>{i + 1}</td><td>{AGENT_LABEL.get(s['agent'], s['agent'])}</td><td>{_f(s['mean_sharpe'], 1)}</td>"
        f"<td>{_f(s['mean_pnl'])}</td><td>{s['round_wins']}</td></tr>"
        for i, s in enumerate(rep["tournament"]["standings"]))
    meta = rep["meta"]

    def show(s):
        return (f"<div class='grid2'><div class='card' data-chart id='c-{s}-pnl'><div class='tip'></div></div>"
                f"<div class='card' data-chart id='c-{s}-inv'><div class='tip'></div></div></div>")

    data = json.dumps(rep, default=float).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Market-Making Benchmark Report</title>
<style>{CSS}</style></head><body><main>
<h1>Adversarial market-making agent: benchmark report</h1>
<p class="sub">Held-out seeds {meta['holdout_seeds'][0]}–{meta['holdout_seeds'][1]} ({meta['n_seeds']} per scenario) plus
{meta['n_random_worlds']} randomly generated worlds the agent was never tuned on. P&amp;L is marked to the hidden true value,
in ticks·lots. Python {meta['python']}, numpy {meta['numpy']}, run time {meta['total_wall_seconds']:.0f}s.</p>
<div class="tiles">{tiles_html}</div>

<h2>Risk-adjusted return by scenario</h2>
<p class="sub">Mean per-run Sharpe; whiskers are 95% bootstrap confidence intervals. Each agent trades alone in an identical seeded world.</p>
<div class="card" data-chart id="c-sharpe"><div class="tip"></div></div>

<h2>Raw P&amp;L by scenario</h2>
<p class="sub">The fixed spread often earns more raw P&amp;L by sitting at its inventory limit; the Sharpe chart shows the risk it takes to do so.</p>
<div class="card" data-chart id="c-pnl"><div class="tip"></div></div>
<details><summary>Table view: all metrics</summary>{_bench_table(rep)}</details>

<h2>Flash crash: P&amp;L and inventory paths</h2>
<p class="sub">A 150-tick crash at step 1,500 with a partial rebound (seed {rep['showcase']['flash_crash']['seed']}). Left: P&amp;L. Right: inventory in lots.</p>
{show('flash_crash')}

<h2>Toxic flow: P&amp;L and inventory paths</h2>
<p class="sub">Two informed traders and a sniper. Left: P&amp;L. Right: inventory in lots.</p>
{show('toxic')}

<h2>Tournament: all agents in one book</h2>
<p class="sub">{rep['tournament']['rounds']} rounds; a round is won by the best Sharpe.</p>
<div class="card"><div class="tw"><table><thead><tr><th>#</th><th>Agent</th><th>Mean Sharpe</th><th>Mean P&amp;L</th><th>Rounds won</th></tr></thead>
<tbody>{st_rows}</tbody></table></div></div>

<h2>Correctness</h2>
<div class="card"><p class="note">Exchange audit (no fill beyond order size, no fill after cancel), cash and position conservation, uncrossed book and
price-time priority checked on <b>{_f(inv['step_checks'])}</b> steps across {inv['runs']} runs;
agent |inventory| never exceeded its limit: <b class="{'ok' if not inv['violations'] else 'bad'}">{'pass' if not inv['violations'] else 'FAIL'}</b>.
Fill-log hash for a repeated run: <code>{det['fill_hash'][:16]}…</code> ({'identical' if det['identical'] else 'DIFFERENT'}).
Kill-switch trips in benchmark: {perf['kill_switch_trips']}.</p></div>
</main>
<script type="application/json" id="data">{data}</script>
<script>{JS}</script></body></html>"""
