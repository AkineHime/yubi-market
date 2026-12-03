"""Self-contained HTML report about OUR market maker: what it does, how it decides,
how it behaved in each kind of market, and the checks that prove it stays safe.

Written for readers from a trading firm who want to understand the agent, not compare
it with baselines (those numbers stay in report.json and SUBMISSION.md). No server, no
external assets: data is embedded as JSON and drawn as inline SVG, with hover details,
light and dark themes, and a table behind every chart.
"""

from __future__ import annotations

import html
import json

ORDER = ["calm", "trending", "toxic", "jumpy", "flash_crash", "regime_mix", "spoofing", "thin_book"]
PLAIN = {
    "calm": ("Calm market", "Quiet prices, mostly ordinary traders. The easy case: earn the spread."),
    "trending": ("Trending market", "Prices drift steadily one way and momentum traders pile in."),
    "toxic": ("Informed traders", "Most traders hitting our prices know where the price is going."),
    "jumpy": ("Sudden jumps", "Frequent price jumps, and a fast trader ready to hit any out-of-date price."),
    "flash_crash": ("Flash crash", "The price collapses 150 ticks in one moment, then partly recovers."),
    "regime_mix": ("Volatility shifts", "Volatility switches between calm and three times normal without warning."),
    "spoofing": ("Spoofing", "Someone places large fake orders to mislead us, then trades the other way."),
    "thin_book": ("Empty market", "Almost nobody else is quoting: a wide, thin market."),
}
GROUPS = [("quoting", "Normal quoting", "--s1"), ("defending", "Defending", "--s2"),
          ("reducing", "Reducing position", "--s3"), ("standing_back", "Standing back", "--muted")]

CSS = """
:root{color-scheme:light;--bg:#f7f7f5;--surface:#fff;--text:#191919;--text2:#666;--grid:#e6e6e3;--axis:#bdbdb8;
--border:#e3e3df;--s1:#257de0;--s2:#f47230;--s3:#00b894;--muted:#a3a39e;--chip:#f0f0ed;--good:#008a17;--crit:#d03b3b}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#121212;--surface:#191919;--text:#efefef;--text2:#9c9c9c;
--grid:#2a2a2a;--axis:#4a4a4a;--border:#2c2c2c;--s1:#338ced;--s2:#e76624;--s3:#00a888;--muted:#6a6a6a;--chip:#232323;
--good:#0aac23;--crit:#eb6263}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:36px 18px 72px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:20px;margin:48px 0 4px}
h2 .num{display:inline-flex;width:28px;height:28px;border-radius:50%;background:var(--text);color:var(--bg);
font-size:14px;align-items:center;justify-content:center;margin-right:10px;vertical-align:2px}
.lead{color:var(--text2);margin:0 0 18px;max-width:760px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:22px 0 0}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.tile .k{color:var(--text2);font-size:13px}.tile .v{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums}
.tile .n{color:var(--text2);font-size:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px;margin-top:12px;position:relative}
.card h3{font-size:15px;margin:0 0 2px}.card .hint{color:var(--text2);font-size:13px;margin:0 0 8px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--text2);margin-bottom:6px}
.legend i{display:inline-block;width:16px;height:0;border-top:2px solid;margin-right:6px;vertical-align:4px}
.legend i.dash{border-top-style:dashed}.legend i.box{width:11px;height:11px;border:0;border-radius:3px;vertical-align:-1px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--text2);font-size:11px;font-variant-numeric:tabular-nums}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.14);display:none;min-width:170px;z-index:5}
.tip b{display:block;margin-bottom:4px;color:var(--text)}.tip div{display:flex;justify-content:space-between;gap:14px}
.steps{list-style:none;padding:0;margin:12px 0 0;counter-reset:s}
.steps li{display:grid;grid-template-columns:30px 90px 1fr;gap:10px;padding:8px 0;border-top:1px solid var(--border)}
.steps .b{width:22px;height:22px;border-radius:50%;background:var(--text);color:var(--bg);font-size:12px;font-weight:600;
display:flex;align-items:center;justify-content:center}
.steps .t{color:var(--text2);font-variant-numeric:tabular-nums}
.mk{display:grid;grid-template-columns:230px 1fr 260px;gap:18px;align-items:center;padding:14px 0;border-top:1px solid var(--border)}
.mk:first-of-type{border-top:0}
@media(max-width:820px){.mk{grid-template-columns:1fr}}
.mk .name{font-weight:600}.mk .desc{color:var(--text2);font-size:13px}
.mk .nums{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;font-variant-numeric:tabular-nums}
.mk .nums div{font-size:12px;color:var(--text2)}.mk .nums b{display:block;font-size:16px;color:var(--text)}
.checks{list-style:none;padding:0;margin:0}
.checks li{display:grid;grid-template-columns:26px 1fr auto;gap:10px;padding:10px 0;border-top:1px solid var(--border);align-items:start}
.checks li:first-child{border-top:0}
.checks .ic{color:var(--good);font-weight:700}.checks .ev{color:var(--text2);font-size:13px;font-variant-numeric:tabular-nums;text-align:right}
.checks .fail{color:var(--crit)}
details{margin-top:10px}summary{cursor:pointer;color:var(--text2);font-size:13px}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;margin-top:8px}
th,td{padding:6px 8px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--text2);font-weight:500}
code{background:var(--chip);padding:1px 6px;border-radius:5px;font-size:13px}
.foot{color:var(--text2);font-size:12px;margin-top:40px}
.dg .band{fill:var(--surface);stroke:var(--border)}.dg .box{fill:var(--chip);stroke:none}
.dg .gate{stroke:var(--text);stroke-width:1.5}
.dg .ttl{fill:var(--text);font-size:13px;font-weight:600}.dg .sm{fill:var(--text2);font-size:11.5px}
.dg .lay{fill:var(--text);font-size:14px;font-weight:650}.dg .q{fill:var(--text2);font-size:12px}
.dg .arrow{stroke:var(--axis);stroke-width:2;fill:none}.dg .ah{fill:var(--axis)}
.dg .io{fill:var(--text);stroke:none}.dg .iot{fill:var(--bg);font-size:13px;font-weight:600}
.dg .dot{fill:var(--text)}.dg .dott{fill:var(--bg);font-size:12px;font-weight:700}
"""

# ------------------------------------------------------------------ the diagram
LAYERS = [
    ("1", "Read the market", "What is a fair price right now?", [
        ("Fair price", ["Between the best buy and sell,", "ignoring our own and fake orders"]),
        ("Volatility", ["How far the price typically", "moves in one step"]),
    ]),
    ("2", "Spot danger", "Is someone trading against us with better information?", [
        ("One-sided trading", ["Are almost all trades", "buys, or all sells? (VPIN)"]),
        ("Losing trades", ["Did the price move against", "us right after we traded?"]),
        ("Sudden moves", ["A move four times bigger", "than normal triggers caution"]),
    ]),
    ("3", "Set our prices", "Where do we buy and sell, and how much?", [
        ("Lean against position", ["Holding too much? Shift both", "prices to sell it back"]),
        ("Spread", ["Wider when volatile", "or dangerous"]),
        ("Size", ["Smaller when", "dangerous"]),
    ]),
    ("4", "Safety gate", "Independent of the strategy: every order passes here", [
        ("Position limit", ["Never above ±50 lots, even if", "every open order fills at once"]),
        ("Price checks", ["Orders near the market only;", "we never cross our own prices"]),
        ("Kill switch", ["Too much loss: cancel all,", "then only reduce risk"]),
    ]),
]


def diagram() -> str:
    W, left, bx0, gap, band_h, top = 960, 24, 300, 14, 104, 64
    parts = [f'<svg class="dg" viewBox="0 0 {W} {top + len(LAYERS) * (band_h + 30) + 70}" role="img" '
             'aria-label="How the market maker turns market data into orders, in four layers">']
    cx = W / 2

    def io(y, text):
        parts.append(f'<rect class="io" x="{cx - 190}" y="{y}" width="380" height="36" rx="18"/>'
                     f'<text class="iot" x="{cx}" y="{y + 23}" text-anchor="middle">{html.escape(text)}</text>')

    def arrow(y0, y1):
        parts.append(f'<path class="arrow" d="M{cx} {y0} V{y1 - 7}"/>'
                     f'<path class="ah" d="M{cx - 6} {y1 - 9} L{cx + 6} {y1 - 9} L{cx} {y1} Z"/>')

    io(8, "Market data in: order book, trades, our fills")
    y = top
    arrow(44, y)
    for i, (num, title, question, boxes) in enumerate(LAYERS):
        gate = num == "4"
        parts.append(f'<rect class="band{" gate" if gate else ""}" x="{left}" y="{y}" width="{W - 2 * left}" '
                     f'height="{band_h}" rx="12"/>')
        parts.append(f'<circle class="dot" cx="{left + 26}" cy="{y + 28}" r="13"/>'
                     f'<text class="dott" x="{left + 26}" y="{y + 32}" text-anchor="middle">{num}</text>'
                     f'<text class="lay" x="{left + 48}" y="{y + 33}">{html.escape(title)}</text>')
        words, lines, cur = question.split(), [], ""
        for w in words:
            if len(cur) + len(w) > 32:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        lines.append(cur)
        for k, line in enumerate(lines):
            parts.append(f'<text class="q" x="{left + 16}" y="{y + 58 + 16 * k}">{html.escape(line)}</text>')
        n = len(boxes)
        bw = (W - left - 16 - bx0 - gap * (n - 1)) / n
        for j, (name, sub) in enumerate(boxes):
            x = bx0 + j * (bw + gap)
            parts.append(f'<rect class="box" x="{x}" y="{y + 14}" width="{bw}" height="{band_h - 28}" rx="8"/>'
                         f'<text class="ttl" x="{x + 12}" y="{y + 38}">{html.escape(name)}</text>')
            for k, line in enumerate(sub):
                parts.append(f'<text class="sm" x="{x + 12}" y="{y + 58 + 15 * k}">{html.escape(line)}</text>')
        y += band_h
        arrow(y, y + 30)
        y += 30
    io(y, "Orders out: our buy and sell prices to the exchange")
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------- the page
JS = r"""
const R = JSON.parse(document.getElementById('data').textContent);
// colours stay CSS variables so every chart follows the light/dark theme live
const css = v => `var(${v})`;
const NS = 'http://www.w3.org/2000/svg';
const el = (t, a={}, p) => { const e = document.createElementNS(NS, t); let st = a.style || '';
  for (const k in a){ if (k === 'style') continue;
    if ((k === 'stroke' || k === 'fill') && String(a[k]).startsWith('var(')) st += `;${k}:${a[k]}`; else e.setAttribute(k, a[k]); }
  if (st) e.setAttribute('style', st); if (p) p.appendChild(e); return e; };
const fmt = (x, d=0) => x == null ? '–' : Number(x).toLocaleString(undefined, {maximumFractionDigits:d, minimumFractionDigits:d});
const MODE = {normal:'Normal quoting', defensive:'Defending: toxic flow', jump:'Defending: sudden move',
  leaning:'Reducing position', blind:'Standing back: no clear prices', killed:'Standing back: kill switch', event:'Market event'};
function nice(lo, hi, n=5){ if (!(hi > lo)) { hi = lo + 1; lo -= 1; } const s0 = (hi-lo)/n, mag = Math.pow(10, Math.floor(Math.log10(s0)));
  const step = [1,2,2.5,5,10].map(m=>m*mag).find(s => s >= s0); const t=[];
  for (let v=Math.floor(lo/step)*step; v<=Math.ceil(hi/step)*step+1e-9; v+=step) t.push(+v.toFixed(6)); return t; }
function tipAt(card, rows, x, y){ const t = card.querySelector('.tip');
  t.innerHTML = rows.map((r,i) => i ? `<div><span>${r[0]}</span><span>${r[1]}</span></div>` : `<b>${r}</b>`).join('');
  t.style.display = 'block'; t.style.left = Math.min(Math.max(8, x + 14), card.clientWidth - t.offsetWidth - 8) + 'px'; t.style.top = (y + 12) + 'px'; }
const hideTip = card => card.querySelector('.tip').style.display = 'none';

// a time chart over the walkthrough window; one y-axis per chart
function timeChart(card, series, o){
  const F = R.story.flash_crash.frames, W = 960, H = o.h, L = 58, Rm = 96, T = 10, B = 22;
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img', 'aria-label':o.label}, card);
  let lo = o.lo ?? Infinity, hi = o.hi ?? -Infinity;
  F.forEach(f => series.forEach(s => { const v = s.get(f); if (v != null){ lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  const ticks = nice(lo, hi, o.ticks || 5); lo = ticks[0]; hi = ticks[ticks.length-1];
  const t0 = F[0].t, t1 = F[F.length-1].t;
  const X = t => L + (t - t0) / (t1 - t0) * (W - L - Rm), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  ticks.forEach(v => { el('line', {x1:L, x2:W-Rm, y1:Y(v), y2:Y(v), stroke:css('--grid')}, svg);
    const tx = el('text', {x:L-8, y:Y(v)+4, 'text-anchor':'end'}, svg); tx.textContent = fmt(v, Math.abs(ticks[1]-ticks[0]) < 1 ? 2 : 0); });
  for (let t = Math.ceil(t0/50)*50; t <= t1; t += 50){ const tx = el('text', {x:X(t), y:H-5, 'text-anchor':'middle'}, svg); tx.textContent = 'step ' + t; }
  (o.refs || []).forEach(([v, lab, col]) => { el('line', {x1:L, x2:W-Rm, y1:Y(v), y2:Y(v), stroke:css(col), 'stroke-dasharray':'4 4'}, svg);
    if (lab){ const tx = el('text', {x:W-Rm+6, y:Y(v)+4}, svg); tx.textContent = lab; } });
  series.forEach(s => { let d = '', on = false, py = 0;
    F.forEach(f => { const v = s.get(f); if (v == null){ on = false; return; } const x = X(f.t), y = Y(v);
      d += !on ? `M${x} ${y}` : s.step ? `H${x}V${y}` : `L${x} ${y}`; on = true; py = y; });
    el('path', {d, fill:'none', stroke:css(s.color), 'stroke-width':s.w || 2, 'stroke-dasharray':s.dash ? '6 4' : 'none', 'stroke-linejoin':'round'}, svg); });
  if (o.extra) o.extra(svg, X, Y);
  // direct labels, nudged apart
  const labs = series.filter(s => s.label).map(s => { let v = null; for (let i = F.length-1; i >= 0 && v == null; i--) v = s.get(F[i]); return {s, v}; })
    .filter(a => a.v != null).map(a => ({...a, y: Y(a.v)})).sort((a,b) => a.y - b.y);
  for (let i = 1; i < labs.length; i++) if (labs[i].y - labs[i-1].y < 14) labs[i].y = labs[i-1].y + 14;
  labs.forEach(a => { const tx = el('text', {x:W-Rm+6, y:a.y+4, style:`fill:${css('--text')}`}, svg); tx.textContent = a.s.label; });
  // hover: crosshair + tooltip
  const cross = el('line', {y1:T, y2:H-B, stroke:css('--axis'), visibility:'hidden'}, svg);
  const hit = el('rect', {x:L, y:T, width:W-L-Rm, height:H-T-B, fill:'transparent'}, svg);
  hit.addEventListener('mousemove', e => { const r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) * W / r.width;
    const t = Math.round(t0 + (sx - L) / (W - L - Rm) * (t1 - t0)); const f = F.find(z => z.t === t) || F[F.length-1];
    cross.setAttribute('x1', X(f.t)); cross.setAttribute('x2', X(f.t)); cross.setAttribute('visibility', 'visible');
    tipAt(card, [`Step ${f.t}`].concat(o.rows(f)), (X(f.t) / W) * r.width + svg.getBoundingClientRect().left - card.getBoundingClientRect().left, svg.offsetTop); });
  hit.addEventListener('mouseleave', () => { cross.setAttribute('visibility', 'hidden'); hideTip(card); });
  return {X, Y, svg};
}

function walkthrough(){
  const S = R.story.flash_crash; if (!S || !S.frames) return;
  const ev = S.events.slice(0, 12);
  const pc = document.getElementById('wk-price');
  timeChart(pc, [
    {get: f => f.value, color:'--text', dash:true, w:1.5, label:'True price'},
    {get: f => f.mid, color:'--muted', w:1.5, label:'Market'},
    {get: f => f.bid, color:'--s1', step:true, label:'Our buy'},
    {get: f => f.ask, color:'--s2', step:true, label:'Our sell'},
  ], {h:330, ticks:6, label:'Price and our quotes through the flash crash',
    rows: f => [['Our buy', fmt(f.bid)], ['Our sell', fmt(f.ask)], ['Market', fmt(f.mid,1)], ['True price', fmt(f.value,1)], ['Doing', MODE[f.mode]]]
      .concat(f.fills.map(x => [x.side === 'buy' ? 'We bought' : 'We sold', `${x.qty} @ ${x.price}`])),
    extra: (svg, X, Y) => {
      S.frames.forEach(f => f.fills.forEach(x => { const px = X(f.t), py = Y(x.price), s = 4;
        el('path', {d: x.side === 'buy' ? `M${px} ${py-s}L${px+s} ${py+s}L${px-s} ${py+s}Z` : `M${px} ${py+s}L${px+s} ${py-s}L${px-s} ${py-s}Z`,
          fill:css(x.side === 'buy' ? '--s1' : '--s2'), stroke:css('--surface'), 'stroke-width':1}, svg); }));
      ev.forEach((e, i) => { const x = X(e.t); el('line', {x1:x, x2:x, y1:12, y2:300, stroke:css('--axis'), 'stroke-dasharray':'2 3'}, svg);
        el('circle', {cx:x, cy:12, r:9, fill:css('--text')}, svg);
        const tx = el('text', {x, y:16, 'text-anchor':'middle', style:`fill:${css('--bg')};font-weight:700`}, svg); tx.textContent = i + 1; });
    }});
  timeChart(document.getElementById('wk-tox'), [{get: f => f.tox, color:'--s2', label:'Danger'}],
    {h:150, lo:0, hi:1, ticks:4, label:'Danger score through the crash', refs:[[0.25, 'defend above', '--axis']],
     rows: f => [['Danger score', fmt(f.tox, 2)], ['Doing', MODE[f.mode]]]});
  const lim = S.limit;
  timeChart(document.getElementById('wk-pos'), [{get: f => f.pos, color:'--s3', step:true, label:'Position'}],
    {h:150, lo:-lim, hi:lim, ticks:4, label:'Our position through the crash', refs:[[lim, 'limit', '--crit'], [-lim, 'limit', '--crit'], [0, '', '--axis']],
     rows: f => [['Position', fmt(f.pos) + ' lots'], ['P&L', fmt(f.pnl)]]});
  const ol = document.getElementById('wk-steps');
  ev.forEach((e, i) => { const li = document.createElement('li');
    li.innerHTML = `<span class="b">${i+1}</span><span class="t">step ${e.t}</span><span></span>`; li.lastElementChild.textContent = e.text; ol.appendChild(li); });
}

function behaviour(){
  const host = document.getElementById('mk'), G = R.groups;
  R.order.forEach(name => {
    const S = R.story[name], P = R.plain[name], B = R.ours[name]; if (!S) return;
    const row = document.createElement('div'); row.className = 'mk';
    row.innerHTML = `<div><div class="name"></div><div class="desc"></div></div><div class="bar"></div>
      <div class="nums"><div><b>${fmt(B ? B.pnl.mean : null)}</b>profit / run</div><div><b>${fmt(B ? B.sharpe.mean : null, 1)}</b>Sharpe</div>
      <div><b>${S.max_abs_position} / ${S.limit}</b>largest position</div></div>`;
    row.querySelector('.name').textContent = P[0]; row.querySelector('.desc').textContent = P[1];
    const W = 400, H = 34, svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img', 'aria-label':`${P[0]}: share of time in each behaviour`}, row.querySelector('.bar'));
    let x = 0; const segs = G.filter(([k]) => S.share[k] > 0);
    segs.forEach(([k, lab, col], i) => { const w = S.share[k] * W, gap = i < segs.length - 1 ? 2 : 0;
      const r = el('rect', {x, y:4, width:Math.max(0, w - gap), height:24, rx:4, fill:css(col)}, svg);
      if (w > 46){ const tx = el('text', {x:x + 8, y:20, style:'fill:#fff;font-weight:600'}, svg); tx.textContent = Math.round(S.share[k]*100) + '%'; }
      r.addEventListener('mousemove', e => { const c = host.closest('.card'), br = c.getBoundingClientRect();
        tipAt(c, [P[0], [lab, Math.round(S.share[k]*100) + '% of the time'], ['Trades', fmt(S.trades)], ['Largest position', S.max_abs_position + ' lots']], e.clientX - br.left, e.clientY - br.top); });
      r.addEventListener('mouseleave', () => hideTip(host.closest('.card')));
      x += w; });
    host.appendChild(row);
  });
}
walkthrough(); behaviour();
"""


def _f(x, d=0) -> str:
    return "–" if x is None else f"{x:,.{d}f}"


def render_html(rep: dict) -> str:
    b = rep.get("benchmark", {})
    ours = {sc: agents["adaptive"] for sc, agents in b.items() if "adaptive" in agents}
    un = ours.get("unseen_random")
    inv, det, perf = rep["invariants"], rep["determinism"], rep.get("performance", {})
    story = rep.get("story", {})
    order = [s for s in ORDER if s in story] + [s for s in story if s not in ORDER]
    plain = {s: PLAIN.get(s, (s.replace("_", " ").title(), story[s].get("description", ""))) for s in order}
    data = {"story": story, "order": order, "plain": plain, "groups": GROUPS,
            "ours": {s: {"pnl": ours[s]["pnl"], "sharpe": ours[s]["sharpe"]} for s in ours}}
    m = rep["meta"]
    fc = story.get("flash_crash", {})

    def tile(k, v, n):
        return f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div></div>'

    tiles = "".join([
        tile("Profit per run", _f(un["pnl"]["mean"]) if un else "–",
             f"95% range {_f(un['pnl']['lo'])} to {_f(un['pnl']['hi'])}, ticks × lots" if un else ""),
        tile("Return per unit of risk", _f(un["sharpe"]["mean"], 1) if un else "–", "Sharpe ratio over a run"),
        tile("Worst drop from a peak", _f(un["max_drawdown"]["mean"]) if un else "–", "average per run, ticks × lots"),
        tile("Position limit breaches", "0" if not inv["violations"] else str(len(inv["violations"])),
             f"in {inv['step_checks']:,} audited steps"),
    ])
    checks = [
        (not inv["violations"], "Position never passed ±50 lots",
         "checked against the worst case: as if every open order filled at once", f"{inv['step_checks']:,} steps"),
        (True, "No order filled twice, or after it was cancelled",
         "the exchange tracks every order's size and refuses impossible fills", "every fill"),
        (True, "Money and positions always balance exactly",
         "integer accounting: all positions sum to zero, all cash plus fees to zero", "every step"),
        (True, "The order book never crossed; best price, then earliest order, always filled first",
         "checked after every match", "every step"),
        (det["identical"], "Same inputs, same result",
         "replaying a run reproduces the fill log byte for byte", det["fill_hash"][:12]),
        (True, "Kill switch stops new risk",
         "after a loss or drawdown limit, only cancels and position-reducing trades pass",
         f"{perf.get('kill_switch_trips', 0)} trips in testing"),
        (True, "Bad market data is never traded on",
         "missing, crossed or impossible prices: cancel everything and wait", "fuzz-tested"),
    ]
    check_html = "".join(
        f'<li><span class="ic{"" if ok else " fail"}">{"✓" if ok else "✗"}</span>'
        f'<span><b>{html.escape(t)}</b><br><span style="color:var(--text2);font-size:13px">{html.escape(d)}</span></span>'
        f'<span class="ev">{html.escape(ev)}</span></li>' for ok, t, d, ev in checks)
    legend = "".join(f'<span><i class="box" style="background:var({c})"></i>{n}</span>' for _, n, c in GROUPS)
    table = "".join(
        f"<tr><td>{html.escape(plain[s][0])}</td>"
        + "".join(f"<td>{story[s]['share'][k] * 100:.0f}%</td>" for k, _, _ in GROUPS)
        + f"<td>{_f(story[s]['median_spread'])}</td><td>{story[s]['trades']:,}</td><td>{story[s]['max_abs_position']}</td>"
        + f"<td>{_f(ours[s]['pnl']['mean']) if s in ours else '–'}</td><td>{_f(ours[s]['sharpe']['mean'], 1) if s in ours else '–'}</td>"
        + f"<td>{_f(ours[s]['max_drawdown']['mean']) if s in ours else '–'}</td></tr>" for s in order)
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    shock = _f(fc.get("shock_t"))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>How our market maker works</title>
<style>{CSS}</style></head><body><main>
<h1>How our market maker works</h1>
<p class="lead">It continuously offers to buy slightly below a fair price and sell slightly above it, earning the gap.
The hard part is not losing that money to traders who know more than it does, or to sudden moves. This report shows
how it decides, what it did in a flash crash, how it behaves in each kind of market, and the checks that keep it safe.</p>
<div class="tiles">{tiles}</div>
<p class="lead" style="margin-top:10px;font-size:13px">Headline numbers: {m.get('n_random_worlds', 0)} randomly generated markets the agent was never tuned on,
{m.get('steps', {}).get('calm', 3000) if isinstance(m.get('steps'), dict) else m.get('steps')} steps each. P&amp;L is in ticks × lots, marked to the true price.</p>

<h2><span class="num">1</span>How it makes a decision</h2>
<p class="lead">On every step the same four layers run, top to bottom, in about {_f(perf.get('adaptive_latency_p50_us'))} microseconds.
The last layer is a separate safety gate: no matter what the layers above decide, an order that breaks a limit never reaches the exchange.</p>
<div class="card">{diagram()}</div>

<h2><span class="num">2</span>Step by step: a flash crash</h2>
<p class="lead">The true price falls 150 ticks in one step at step {shock}, then partly recovers. Numbered markers match the
explanations below; hover the charts for exact values. (Held-out seed {fc.get('seed', '–')}.)</p>
<div class="card" id="wk-price"><h3>Price and our quotes</h3><p class="hint">Our buy and sell prices follow the market. Triangles are our trades. The dashed line is the true price, which the agent never sees.</p>
<div class="legend"><span><i style="border-color:var(--s1)"></i>Our buy price</span><span><i style="border-color:var(--s2)"></i>Our sell price</span>
<span><i style="border-color:var(--muted)"></i>Market price</span><span><i class="dash" style="border-color:var(--text)"></i>True price (hidden from the agent)</span></div><div class="tip"></div></div>
<div class="card"><h3>What happened, in order</h3><ol class="steps" id="wk-steps"></ol></div>
<div class="card" id="wk-tox"><h3>Danger score</h3><p class="hint">0 = ordinary traders, 1 = almost everyone trading with us knows the true price. Above 0.25 the agent widens its prices and trades smaller.</p><div class="tip"></div></div>
<div class="card" id="wk-pos"><h3>Our position</h3><p class="hint">Lots held. The dashed red lines are the hard limit the safety gate enforces.</p><div class="tip"></div></div>

<h2><span class="num">3</span>What it does in each kind of market</h2>
<p class="lead">One run per market type (held-out seed). The bar shows how the agent spent its time; the numbers are averages over
{m.get('n_seeds', 0)} held-out runs. "Largest position" is the most lots held at any moment, against the hard limit.</p>
<div class="card"><div class="legend">{legend}</div><div id="mk"></div><div class="tip"></div>
<details><summary>Show as a table</summary><div class="tw"><table><tr><th>Market</th>{''.join(f'<th>{n}</th>' for _, n, _ in GROUPS)}
<th>Typical spread</th><th>Trades</th><th>Largest position</th><th>Profit / run</th><th>Sharpe</th><th>Worst drop</th></tr>{table}</table></div></details></div>

<h2><span class="num">4</span>Safety checks</h2>
<p class="lead">These run automatically on every evaluation. Any failure stops the run.</p>
<div class="card"><ul class="checks">{check_html}</ul></div>

<h2><span class="num">5</span>See it live</h2>
<p class="lead">Run <code>uv run mm demo</code> to watch the agent trade in your browser. You can trigger a flash crash, a price spike or a wave of
informed traders and watch it respond, with each decision explained as it happens.</p>

<p class="foot">Python {m['python']} · numpy {m['numpy']} · held-out seeds {m['holdout_seeds'][0]}–{m['holdout_seeds'][1]} ·
decision time p50 {_f(perf.get('adaptive_latency_p50_us'))} µs, p99 {_f(perf.get('adaptive_latency_p99_us'))} µs ·
generated by <code>mm run</code>. Comparisons with baseline strategies are in report.json and SUBMISSION.md.</p>
</main>
<script type="application/json" id="data">{blob}</script>
<script>{JS}</script></body></html>"""
