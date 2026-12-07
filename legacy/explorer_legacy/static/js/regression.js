import {
  ARMS, DEATHS, api, armColor, badge, base, binomTail, card, chart, css, dataTable, downloadCSV, field, fmt, h, legend,
  link, median, pageHead, params, seg, select, setParams, stat, tt, xCategory, xValue, yValue,
} from './core.js';
import { prepare, summarize } from './heldout.js';

const REG = 'regression';
const regColor = () => css('--series-5');
const STRATA = [];
for (const s of [1, 2, 3]) for (const m of ['fixed', 'shuffled', 'remap']) STRATA.push([s, m]);

export async function render(root) {
  const [R, H, E] = await Promise.all([api.get('/api/regression'), api.get('/api/heldout'), api.get('/api/endurance').catch(() => null)]);
  const { C, keys, short } = prepare(H);
  // Treat the regression as one more controller on the same rooms.
  const ctrl = { ...H.controllers, [REG]: { label: 'ridge regression', arm: 'regression', kind: 'regression', intact: R.intact } };
  const label = (k) => (k === REG ? 'ridge regression' : short(k));
  const colorOf = (k, t) => (k === REG ? regColor() : ctrl[k].arm === 'baseline' ? t.neutralMark : armColor(ctrl[k].arm));
  const all = H.rooms.stage.map((_, i) => i);
  const st3 = all.filter((i) => H.rooms.stage[i] === 3);
  const sum = (k, idx = all) => summarize(H, C, ctrl[k].intact, idx);
  const S = Object.fromEntries([REG, ...keys].map((k) => [k, { all: sum(k), s3: sum(k, st3) }]));
  const evolved = keys.filter((k) => !k.startsWith('baseline/'));
  const best = (arm) => evolved.filter((k) => ctrl[k].arm === arm && ctrl[k].kind === 'finalist').reduce((a, b) => (S[b].all.survival > S[a].all.survival ? b : a));
  const bf = best('fixed'), bp = best('plastic');
  const champ = evolved.find((k) => ctrl[k].kind === 'endurance');
  const mcn = (a, b) => {
    const A = ctrl[a].intact[C.survived], B = ctrl[b].intact[C.survived];
    let x = 0, y = 0; for (let i = 0; i < A.length; i++) { if (A[i] && !B[i]) x++; else if (!A[i] && B[i]) y++; }
    return { x, y, p: binomTail(x, x + y) };
  };
  const sup = (s) => s.replace(/[-0-9]/g, (c) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]);
  const pstr = (p) => { if (p === 0) return `< 10${sup('-300')}`; if (p >= 1e-4) return p.toFixed(4); const [m, e] = p.toExponential(0).split('e'); return `${m} × 10${sup(String(+e))}`; };
  const rep = R.reproduction;
  const ex = R.exploration;
  const evo = R.evolution;
  const ratio = (evo.fixed.ticks + evo.plastic.ticks) / 2 / ex.ticks;

  root.append(pageHead('Evolution vs regression',
    'The project’s regression controller (temper/regression.py) is a conventional learned baseline. It fits one linear model per action to predict future reward from the same binary senses the evolved brains receive, then always takes the action with the highest prediction. Every comparison here uses the same locked rooms as the held-out page.'));
  root.append(h('div', { class: 'callout' }, h('b', {}, 'Ridge, not logistic. '),
    'The baseline is ridge regression: linear least squares with an L2 penalty, fitted to continuous discounted returns. Logistic regression would predict class probabilities, for example the chance of surviving, through a sigmoid. Nothing in the repository fits a logistic model; ask if you want one added as a second baseline.'));
  root.append(h('div', { class: 'callout info' }, badge(rep.mismatched === 0 ? 'Reproduced exactly' : `${rep.mismatched} mismatches`, rep.mismatched === 0 ? 'good' : 'bad'), ' ',
    `The regression run evaluated its saved model on the first ${rep.rooms} locked rooms, the same rooms as held-out rooms 0–${rep.rooms - 1}. The explorer re-ran that model and matched every room, then extended it to all ${all.length.toLocaleString('en-US')} rooms so it compares on the same footing as the evolved controllers.`));

  // ── headline ───────────────────────────────────────────────────────
  const rr = S[REG].all;
  root.append(h('div', { class: 'stats' },
    stat('Regression survival', fmt.pct(rr.survival), `random pressing ${fmt.pct(S['baseline/random'].all.survival)}, idle ${fmt.pct(S['baseline/idle'].all.survival)}`),
    stat('Regression comfort', fmt.pct(rr.comfort), `best evolved ${fmt.pct(Math.max(...evolved.map((k) => S[k].all.comfort)))}, reference ${fmt.pct(S['baseline/reference'].all.comfort)}`),
    stat('Best evolved survival', fmt.pct(S[bf].all.survival), `${bf}, fixed wiring`),
    stat('Training experience', `${fmt.compact(ex.ticks)} vs ${fmt.compact((evo.fixed.ticks + evo.plastic.ticks) / 2)}`, `room ticks: regression vs each evolutionary arm (≈${Math.round(ratio).toLocaleString('en-US')}×)`)));

  // ── how it works ───────────────────────────────────────────────────
  root.append(h('div', { class: 'grid two' },
    card('How the regression controller works', null, h('dl', { class: 'kv' },
      h('dt', {}, 'Inputs'), h('dd', {}, `${R.features.length} binary features: a bias, a five-button-panel flag, an impairment flag, the 15 senses now and the 15 senses on the previous tick.`),
      h('dt', {}, 'Model'), h('dd', {}, `${R.actions.length} independent linear models, one per action (wait, buttons 0–4), ${(R.actions.length * R.features.length).toLocaleString('en-US')} weights in total.`),
      h('dt', {}, 'Target'), h('dd', {}, `Discounted return with γ = ${R.gamma}. Reward: ${R.reward}.`),
      h('dt', {}, 'Fitting'), h('dd', {}, 'Closed-form ridge solution (normal equations with an identity prior), solved once.'),
      h('dt', {}, 'Training data'), h('dd', {}, `${ex.episodes.toLocaleString('en-US')} random-exploration rooms (${R.training_batches} selection batches × 9), ${ex.ticks.toLocaleString('en-US')} ticks. The random explorer survived ${fmt.pct(ex.survived / ex.episodes)} of them.`),
      h('dt', {}, 'Policy'), h('dd', {}, 'Deterministic greedy: highest predicted return, first action on ties. It never updates after fitting.'))),
    card('How the evolved controllers differ', null, h('dl', { class: 'kv' },
      h('dt', {}, 'Inputs'), h('dd', {}, 'The same 15 senses, as boolean sensory ports, but no explicit memory of the previous tick: recurrent wiring has to provide it.'),
      h('dt', {}, 'Model'), h('dd', {}, 'An inherited spiking circuit (about 20–30 hidden neurons and 40–90 edges), a firing threshold and a motor cooldown.'),
      h('dt', {}, 'Learning'), h('dd', {}, 'Selection across generations; within a life, synaptic traces and (in one arm) structural rewiring.'),
      h('dt', {}, 'Experience'), h('dd', {}, `Fixed wiring: ${evo.fixed.lifetimes.toLocaleString('en-US')} selection lifetimes, ${fmt.compact(evo.fixed.ticks)} ticks, ${evo.fixed.compute_hours} h. Live rewiring: ${evo.plastic.lifetimes.toLocaleString('en-US')} lifetimes, ${fmt.compact(evo.plastic.ticks)} ticks, ${evo.plastic.compute_hours} h (validation lifetimes not counted).`),
      h('dt', {}, 'Policy'), h('dd', {}, 'Motor spikes vote for buttons; a seeded draw breaks ties. Health loss suppresses spikes.')))));

  // ── survival & comfort ─────────────────────────────────────────────
  const order = [REG, ...keys].sort((a, b) => S[b].all.survival - S[a].all.survival);
  const survEl = h('div', { class: 'chart tall' }), comfEl = h('div', { class: 'chart tall' });
  root.append(card(`All controllers on the same ${all.length.toLocaleString('en-US')} rooms`,
    'Mean over every locked room, sorted by survival. Whiskers are 95% Wilson intervals.',
    legend([{ label: 'Ridge regression', color: 'var(--series-5)', kind: 'sw' }, { label: 'Fixed-wiring controller', color: armColor('fixed'), kind: 'sw' }, { label: 'Rewiring controller', color: armColor('plastic'), kind: 'sw' }, { label: 'Baseline', color: 'var(--neutral-mark)', kind: 'sw' }]),
    h('div', { class: 'grid two' }, h('div', {}, h('h3', {}, 'Survival'), survEl), h('div', {}, h('h3', {}, 'Time in comfort'), comfEl))));
  const bars = (metric) => (t) => ({
    ...base(t, { grid: { left: 180, right: 56, top: 6, bottom: 30 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const k = order[q.dataIndex], r = S[k].all; return tt(label(k), [{ label: 'Survival', value: `${fmt.pct(r.survival)} (${r.survivors.toLocaleString('en-US')}/${r.n.toLocaleString('en-US')})` }, { label: '95% interval', value: `${fmt.pct(r.lo)}–${fmt.pct(r.hi)}` }, { label: 'Comfort', value: fmt.pct(r.comfort) }, { label: 'Presses per room', value: fmt.num(r.presses, 1) }]); } },
    xAxis: xValue(t, { min: 0, max: metric === 'survival' ? 1 : null, axisLabel: { formatter: (v) => Math.round(v * 100) + '%' } }),
    yAxis: { type: 'category', inverse: true, data: order.map(label), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
    series: [
      { type: 'bar', barWidth: 13, data: order.map((k) => ({ value: S[k].all[metric], itemStyle: { color: colorOf(k, t), borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: 'right', color: t.text1, fontSize: 11, distance: metric === 'survival' ? 12 : 5, formatter: (q) => fmt.pct(q.value) } },
      metric === 'survival' ? { type: 'custom', silent: true, data: order.map((k, i) => [S[k].all.lo, S[k].all.hi, i]), renderItem: (pp, api) => {
        const a = api.coord([api.value(0), api.value(2)]), b = api.coord([api.value(1), api.value(2)]);
        const style = { stroke: t.text1, lineWidth: 1.2 };
        return { type: 'group', children: [{ type: 'line', shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style }, { type: 'line', shape: { x1: a[0], y1: a[1] - 4, x2: a[0], y2: a[1] + 4 }, style }, { type: 'line', shape: { x1: b[0], y1: b[1] - 4, x2: b[0], y2: b[1] + 4 }, style }] };
      } } : null,
    ].filter(Boolean),
  });
  chart(survEl, bars('survival'));
  chart(comfEl, bars('comfort'));

  // ── head to head ───────────────────────────────────────────────────
  const rows = keys.map((k) => {
    const m = mcn(REG, k);
    let dc = 0; for (const i of all) dc += R.intact[C.comfort][i] - ctrl[k].intact[C.comfort][i];
    return { key: k, label: label(k), arm: ctrl[k].arm, ds: 100 * (m.x - m.y) / all.length, onlyReg: m.x, onlyOther: m.y, p: m.p, dc: 100 * dc / all.length };
  }).sort((a, b) => a.ds - b.ds);
  const hhEl = h('div', { class: 'chart', style: { height: Math.max(320, rows.length * 24 + 50) + 'px' } });
  let opponent = params().get('vs') || bf;
  const roomBox = h('div');
  root.append(card('Head to head: regression against every controller',
    'Survival difference on matched rooms (regression minus the other controller). The exact McNemar test uses only the discordant rooms, where exactly one of the two survives.',
    hhEl,
    dataTable([
      { key: 'label', label: 'Opponent' },
      { key: 'ds', label: 'Δ survival (regression − opponent)', num: true, fmt: (v) => fmt.pp(v, 1) },
      { key: 'dc', label: 'Δ comfort', num: true, fmt: (v) => fmt.pp(v, 1) },
      { key: 'onlyReg', label: 'Only regression survives', num: true, fmt: fmt.int },
      { key: 'onlyOther', label: 'Only opponent survives', num: true, fmt: fmt.int },
      { key: 'p', label: 'McNemar p', num: true, fmt: (v) => pstr(v) },
    ], rows, { sortable: true, onRow: (r) => { opponent = r.key; drawRooms(); } }),
    h('p', { class: 'foot' }, 'Click a row to list the rooms that split the two controllers.'), roomBox));
  chart(hhEl, (t) => ({
    ...base(t, { grid: { left: 180, right: 70, top: 6, bottom: 34 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const r = rows[q.dataIndex]; return tt(`Regression vs ${r.label}`, [{ label: 'Δ survival', value: fmt.pp(r.ds) }, { label: 'Only regression survives', value: r.onlyReg.toLocaleString('en-US') }, { label: 'Only opponent survives', value: r.onlyOther.toLocaleString('en-US') }, { label: 'McNemar p', value: pstr(r.p) }]); } },
    xAxis: xValue(t, { name: 'Survival difference, regression − opponent (pp)', axisLabel: { formatter: (v) => (v > 0 ? '+' : '') + v } }),
    yAxis: { type: 'category', inverse: true, data: rows.map((r) => r.label), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
    series: [{ type: 'bar', barWidth: 12, data: rows.map((r) => ({ value: +r.ds.toFixed(3), itemStyle: { color: r.arm === 'baseline' ? t.neutralMark : armColor(r.arm), borderRadius: r.ds >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3] } })),
      label: { show: true, position: 'right', color: t.text2, fontSize: 10.5, formatter: (q) => fmt.pp(q.value, 1) },
      markLine: { symbol: 'none', silent: true, lineStyle: { color: t.axis }, label: { show: false }, data: [{ xAxis: 0 }] } }],
  }));
  function drawRooms() {
    setParams({ vs: opponent });
    const A = R.intact[C.survived], B = ctrl[opponent].intact[C.survived];
    const diff = all.filter((i) => A[i] !== B[i]);
    const oarm = ctrl[opponent].arm === 'baseline' ? 'fixed' : ctrl[opponent].arm;
    const href = (i) => link('lab', { arm: 'fixed', id: 'baseline/regression', stage: H.rooms.stage[i], mode: H.rooms.mode[i], seed: H.rooms.seed[i], vs: opponent, vsarm: oarm });
    roomBox.replaceChildren(h('h3', {}, `Rooms split between regression and ${label(opponent)} (first 60 of ${diff.length.toLocaleString('en-US')})`),
      h('div', { class: 'chips-list' }, diff.slice(0, 60).map((i) => h('a', { href: href(i), title: `stage ${H.rooms.stage[i]} ${H.rooms.mode[i]}, ${H.rooms.warm[i] > 0 ? 'warm' : 'cold'}, delay ${H.rooms.delay[i]}` },
        `#${i} s${H.rooms.stage[i]} ${H.rooms.mode[i].slice(0, 3)} → ${A[i] ? 'regression' : 'other'}`))),
      h('p', { class: 'foot' }, 'Each link opens the room in the room lab with both controllers side by side, including the regression’s per-action predictions.'));
  }
  drawRooms();

  // ── strata ─────────────────────────────────────────────────────────
  const heatKeys = [REG, bf, bp, champ, 'baseline/random', 'baseline/idle', 'baseline/reference'];
  const heatEl = h('div', { class: 'chart', style: { height: '400px' } });
  let metric = 'survival';
  root.append(card('Stage × panel mode',
    'The regression flag for a five-button panel lets it treat stage 3 differently, but nothing in its inputs tells it which button does what. Under fixed panels a linear model could in principle learn the mapping.',
    h('div', { class: 'controls' }, field('Metric', seg([['survival', 'Survival'], ['comfort', 'Comfort'], ['ticks', 'Mean ticks lived'], ['presses', 'Presses per room']], metric, (v) => { metric = v; drawHeat(); }))), heatEl));
  const heat = chart(heatEl, () => ({}));
  function drawHeat() {
    const cells = [];
    heatKeys.forEach((k, x) => STRATA.forEach(([s, m], y) => {
      const r = sum(k, all.filter((i) => H.rooms.stage[i] === s && H.rooms.mode[i] === m));
      cells.push([x, y, +r[metric].toFixed(4)]);
    }));
    const pct = metric === 'survival' || metric === 'comfort';
    const vmax = pct ? 1 : Math.max(...cells.map((c) => c[2]));
    heat.render((t) => ({
      ...base(t, { grid: { left: 120, right: 80, top: 10, bottom: 70 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(label(heatKeys[q.value[0]]), [{ label: `Stage ${STRATA[q.value[1]][0]} · ${STRATA[q.value[1]][1]}`, value: pct ? fmt.pct(q.value[2]) : fmt.num(q.value[2], 1) }]) },
      xAxis: xCategory(t, heatKeys.map(label), { axisLabel: { color: t.text2, rotate: 25, interval: 0, fontSize: 11 } }),
      yAxis: { type: 'category', inverse: true, data: STRATA.map(([s, m]) => `Stage ${s} · ${m}`), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      visualMap: { min: 0, max: vmax, orient: 'vertical', right: 4, top: 'middle', itemHeight: 160, itemWidth: 10, calculable: false, text: [pct ? '100%' : fmt.num(vmax, 0), '0'], textStyle: { color: t.text2, fontSize: 11 }, inRange: { color: [t.seq[0], t.seq[2], t.seq[4], t.seq[6], t.seq[7]] } },
      series: [{ type: 'heatmap', itemStyle: { borderColor: t.surface1, borderWidth: 2 },
        data: cells.map((c) => ({ value: c, label: { color: (t.dark ? c[2] / vmax < 0.6 : c[2] / vmax > 0.55) ? '#ffffff' : (t.dark ? '#0b0b0b' : '#191919') } })),
        label: { show: true, fontSize: 10.5, formatter: (q) => (pct ? fmt.pct(q.value[2], 0) : fmt.num(q.value[2], 1)) } }],
    }));
  }
  drawHeat();

  // ── outcomes + conditions ──────────────────────────────────────────
  const outEl = h('div', { class: 'chart', style: { height: '300px' } });
  const condRows = [];
  const conds = [['warm', (v) => (v > 0 ? 'warm room' : 'cold room')], ['power0', (v, i) => (H.rooms.stage[i] < 3 ? null : v ? 'stage 3, power starts on' : 'stage 3, power starts off')], ['vent0', (v, i) => (H.rooms.stage[i] < 3 ? null : v ? 'stage 3, vent starts open' : 'stage 3, vent starts closed')], ['delay', (v) => (v ? `${v}-tick delay` : 'no delay (stage 1)')]];
  for (const [f, lab] of conds) {
    const groups = {};
    H.rooms[f].forEach((v, i) => { const g = lab(v, i); if (g) (groups[g] ||= []).push(i); });
    for (const [g, idx] of Object.entries(groups)) {
      const row = { cond: g, n: idx.length };
      for (const k of [REG, bf, bp, 'baseline/reference']) row[k] = sum(k, idx).survival;
      condRows.push(row);
    }
  }
  root.append(h('div', { class: 'grid two' },
    card('How lifetimes end', 'Share of all rooms by outcome.', legend(DEATHS.map((d, i) => ({ label: d, color: `var(--series-${i + 1})`, kind: 'sw' }))), outEl),
    card('Survival by room condition', 'Conditions fixed at birth. A “power starts off” room needs a press on the right button before any heating or cooling works.',
      dataTable([{ key: 'cond', label: 'Rooms' }, { key: 'n', label: 'n', num: true, fmt: fmt.int }, { key: REG, label: 'Regression', num: true, fmt: (v) => fmt.pct(v) }, { key: bf, label: `${bf} (fixed)`, num: true, fmt: (v) => fmt.pct(v) }, { key: bp, label: `${bp} (rewiring)`, num: true, fmt: (v) => fmt.pct(v) }, { key: 'baseline/reference', label: 'Reference', num: true, fmt: (v) => fmt.pct(v) }], condRows, { sortable: false }))));
  const outKeys = [REG, bf, bp, champ, 'baseline/random', 'baseline/idle', 'baseline/reference'];
  chart(outEl, (t) => ({
    ...base(t, { grid: { left: 170, right: 16, top: 6, bottom: 30 } }),
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...base(t).tooltip, formatter: (ps) => tt(label(outKeys[ps[0].dataIndex]), ps.map((q) => ({ color: t.series[q.seriesIndex], label: DEATHS[q.seriesIndex], value: fmt.pct(q.value) }))) },
    xAxis: xValue(t, { min: 0, max: 1, axisLabel: { formatter: (v) => Math.round(v * 100) + '%' } }),
    yAxis: { type: 'category', inverse: true, data: outKeys.map(label), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
    series: DEATHS.map((d, j) => ({ type: 'bar', name: d, stack: 'o', barWidth: 16, data: outKeys.map((k) => S[k].all.deaths[j] / S[k].all.n), itemStyle: { color: t.series[j], borderColor: t.surface1, borderWidth: 1 } })),
  }));

  // ── experience ─────────────────────────────────────────────────────
  const expEl = h('div', { class: 'chart', style: { height: '200px' } });
  const exp = [['Ridge regression', ex.ticks, rr.survival, 'regression'], [ARMS.fixed.label, evo.fixed.ticks, S[bf].all.survival, 'fixed'], [ARMS.plastic.label, evo.plastic.ticks, S[bp].all.survival, 'plastic']];
  root.append(card('How much experience each approach used',
    `Room ticks simulated to produce the controller, on a log scale. Labels show the resulting held-out survival (best finalist for each arm). The regression saw about ${Math.round(ratio).toLocaleString('en-US')}× less experience, and all of it came from a random policy; it never refits on its own behaviour. That gap is part of the comparison: this is not a like-for-like test of learning algorithms at equal budget.`,
    expEl));
  chart(expEl, (t) => ({
    ...base(t, { grid: { left: 140, right: 170, top: 6, bottom: 34 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const e = exp[q.dataIndex]; return tt(e[0], [{ label: 'Room ticks', value: e[1].toLocaleString('en-US') }, { label: 'Held-out survival', value: fmt.pct(e[2]) }]); } },
    xAxis: xValue(t, { type: 'log', min: 1e4, max: 1e9, name: 'Room ticks of experience (log)' }),
    yAxis: { type: 'category', inverse: true, data: exp.map((e) => e[0]), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
    series: [{ type: 'bar', barWidth: 14, data: exp.map((e) => ({ value: e[1], itemStyle: { color: e[3] === 'regression' ? regColor() : armColor(e[3]), borderRadius: [0, 4, 4, 0] } })),
      label: { show: true, position: 'right', color: t.text1, fontSize: 11, formatter: (q) => `${fmt.compact(q.value)} ticks → ${fmt.pct(exp[q.dataIndex][2])} survival` } }],
  }));

  // ── weights ────────────────────────────────────────────────────────
  const wEl = h('div', { class: 'chart', style: { height: `${R.features.length * 19 + 80}px` } });
  let centred = true;
  const actEl = h('div', { class: 'chart short' });
  root.append(h('div', { class: 'split' },
    card('What the regression learned',
      'Weights of each action’s linear model. Only differences between actions change the choice, so the default view subtracts each feature’s mean across actions. Blue features push towards an action, red away. Buttons are physical positions; the panel mapping is hidden from the model.',
      h('div', { class: 'controls' }, field('View', seg([['c', 'Relative to mean action'], ['r', 'Raw weights']], 'c', (v) => { centred = v === 'c'; drawW(); }))), wEl),
    card('How often it chooses each action', `${(R.action_counts.reduce((a, b) => a + b, 0)).toLocaleString('en-US')} ticks over the held-out rooms. It presses on ${fmt.pct(1 - R.action_counts[0] / R.action_counts.reduce((a, b) => a + b, 0), 0)} of ticks (${fmt.num(rr.presses, 1)} presses per room); ${bf} averages ${fmt.num(S[bf].all.presses, 1)}.`,
      actEl, h('h3', {}, 'Presses per room'), dataTable([{ key: 'label', label: 'Controller' }, { key: 'p', label: 'Presses per room', num: true, fmt: (v) => fmt.num(v, 1) }, { key: 'e', label: 'Device energy¹', num: true, fmt: (v) => fmt.num(v, 1) }],
        [REG, bf, bp, champ, 'baseline/random', 'baseline/reference'].map((k) => ({ label: label(k), p: S[k].all.presses, e: S[k].all.energy })), { sortable: true }),
      h('p', { class: 'foot' }, '¹ Mean over surviving rooms.'))));
  const W = chart(wEl, () => ({}));
  function drawW() {
    const nF = R.features.length, nA = R.actions.length;
    const cells = [];
    let vmax = 0;
    for (let f = 0; f < nF; f++) {
      const m = R.weights.reduce((acc, row) => acc + row[f], 0) / nA;
      for (let a = 0; a < nA; a++) {
        const v = R.weights[a][f] - (centred ? m : 0);
        vmax = Math.max(vmax, Math.abs(v));
        cells.push([a, f, +v.toFixed(3)]);
      }
    }
    W.render((t) => ({
      ...base(t, { grid: { left: 200, right: 70, top: 34, bottom: 16 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(`${R.features[q.value[1]]} → ${R.actions[q.value[0]]}`, [{ label: centred ? 'Weight minus mean' : 'Weight', value: q.value[2].toFixed(3) }, { label: 'Raw weight', value: R.weights[q.value[0]][q.value[1]].toFixed(3) }]) },
      xAxis: xCategory(t, R.actions, { position: 'top', axisLabel: { color: t.text2, interval: 0 } }),
      yAxis: { type: 'category', inverse: true, data: R.features, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 10.5, interval: 0 } },
      visualMap: { min: -vmax, max: vmax, orient: 'vertical', right: 4, top: 'middle', itemHeight: 180, itemWidth: 10, calculable: false, text: [`+${vmax.toFixed(1)}`, `−${vmax.toFixed(1)}`], textStyle: { color: t.text2, fontSize: 11 }, inRange: { color: [t.divNeg, t.divMid, t.divPos] } },
      series: [{ type: 'heatmap', data: cells, itemStyle: { borderColor: t.surface1, borderWidth: 1 }, emphasis: { itemStyle: { borderColor: t.text1, borderWidth: 1 } } }],
    }));
  }
  drawW();
  chart(actEl, (t) => {
    const total = R.action_counts.reduce((a, b) => a + b, 0);
    return {
      ...base(t, { grid: { left: 70, right: 50, top: 6, bottom: 24 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(R.actions[q.dataIndex], [{ label: 'Share of ticks', value: fmt.pct(q.value) }, { label: 'Ticks', value: R.action_counts[q.dataIndex].toLocaleString('en-US') }]) },
      xAxis: xValue(t, { min: 0, axisLabel: { formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', inverse: true, data: R.actions, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      series: [{ type: 'bar', barWidth: 12, data: R.action_counts.map((c) => ({ value: c / total, itemStyle: { color: regColor(), borderRadius: [0, 3, 3, 0] } })), label: { show: true, position: 'right', color: t.text1, fontSize: 11, formatter: (q) => fmt.pct(q.value, 0) } }],
    };
  });

  // ── stage 4 ────────────────────────────────────────────────────────
  if (E) {
    const ec = Object.fromEntries(E.columns.map((c, i) => [c, i]));
    const s4 = R.stage4;
    const stats = (alive, capCol, record) => ({ reach: alive.filter((v) => v >= 100).length / alive.length, cap: capCol.filter(Boolean).length / alive.length, median: median(alive), record });
    const rows4 = [{ key: REG, label: 'ridge regression', arm: 'regression', ...stats(s4.rooms[0], s4.rooms[3], s4.record_room[0]) },
      ...Object.entries(E.controllers).map(([k, c]) => ({ key: k, label: c.kind === 'baseline' ? c.label : `${k} · ${c.kind === 'endurance' ? 'champion' : c.kind === 'stage3-pass' ? 'stage 3 pass' : c.arm === 'plastic' ? 'rewiring' : 'fixed'}`, arm: c.kind === 'baseline' ? 'baseline' : c.arm, ...stats(c.rooms[ec.ticks_alive], c.rooms[ec.alive_at_cap], c.record_room[ec.ticks_alive]) }))]
      .sort((a, b) => b.reach - a.reach);
    const el4 = h('div', { class: 'chart tall' });
    root.append(card(`Stage 4: ${s4.rooms[0].length} fresh uncapped rooms`,
      `The same fresh stage 4 rooms as the endurance page, capped at ${s4.cap.toLocaleString('en-US')} ticks. The regression was trained on 96-tick rooms only. In the record room it lives ${s4.record_room[0]} ticks.`,
      legend([{ label: 'Reached 100 ticks', color: 'var(--seq-3)', kind: 'sw' }, { label: `Alive at ${s4.cap.toLocaleString('en-US')}`, color: 'var(--seq-6)', kind: 'sw' }]), el4));
    chart(el4, (t) => ({
      ...base(t, { grid: { left: 190, right: 50, top: 6, bottom: 28 } }),
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...base(t).tooltip, formatter: (ps) => { const r = rows4[ps[0].dataIndex]; return tt(r.label, [...ps.map((q) => ({ color: q.color, label: q.seriesName, value: fmt.pct(q.value) })), { label: 'Median ticks alive', value: fmt.int(r.median) }, { label: 'Record room', value: fmt.int(r.record) }]); } },
      xAxis: xValue(t, { min: 0, max: 1, axisLabel: { formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', inverse: true, data: rows4.map((r) => r.label), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
      series: [
        { type: 'bar', name: 'Reached 100 ticks', barWidth: 8, barGap: '30%', data: rows4.map((r) => ({ value: r.reach, itemStyle: { color: r.key === REG ? regColor() : t.seq[3], borderRadius: [0, 3, 3, 0] } })) },
        { type: 'bar', name: `Alive at ${s4.cap.toLocaleString('en-US')}`, barWidth: 8, data: rows4.map((r) => ({ value: r.cap, itemStyle: { color: t.seq[6], borderRadius: [0, 3, 3, 0] } })) },
      ],
    }));
  }

  // ── takeaways + download ───────────────────────────────────────────
  const mR = mcn(REG, 'baseline/random'), mI = mcn(REG, 'baseline/idle'), mF = mcn(REG, bf), mP = mcn(REG, bp);
  const f1 = (k) => sum(k, all.filter((i) => H.rooms.stage[i] === 1 && H.rooms.mode[i] === 'fixed')).survival;
  root.append(card('What the comparison shows', null, h('ul', {},
    h('li', {}, `The regression barely beats doing nothing. It survives ${fmt.pct(rr.survival)} of rooms, against ${fmt.pct(S['baseline/idle'].all.survival)} for idle (McNemar p ${pstr(mI.p)}) and ${fmt.pct(S['baseline/random'].all.survival)} for random pressing (p ${pstr(mR.p)}). Its comfort (${fmt.pct(rr.comfort)}) is close to random’s.`),
    h('li', {}, `Every evolved controller beats it. The best fixed finalist survives ${fmt.pct(S[bf].all.survival)} (only ${mF.x.toLocaleString('en-US')} rooms go the regression’s way against ${mF.y.toLocaleString('en-US')} the other way), and the best rewiring finalist ${fmt.pct(S[bp].all.survival)} (${mP.x.toLocaleString('en-US')} vs ${mP.y.toLocaleString('en-US')}).`),
    h('li', {}, `It presses a button on ${fmt.pct(1 - R.action_counts[0] / R.action_counts.reduce((a, b) => a + b, 0), 0)} of ticks (${fmt.num(rr.presses, 1)} per room, against ${fmt.num(S['baseline/random'].all.presses, 1)} for random pressing). Pressing often is not itself the problem: ${bp} presses ${fmt.num(S[bp].all.presses, 1)} times per room and survives ${fmt.pct(S[bp].all.survival)}. Even with a fixed panel in stage 1, where a linear model could in principle learn the button layout, it survives ${fmt.pct(f1(REG))} against ${fmt.pct(f1(bf))} for ${bf}.`),
    h('li', {}, `The evolutionary runs used about ${Math.round(ratio).toLocaleString('en-US')}× more room experience. A fair test of learning efficiency would give the regression more data, or refit it on its own trajectories, before drawing conclusions about method rather than budget.`)),
    h('div', { class: 'row', style: { marginTop: '10px' } },
      h('button', { class: 'small', onclick: () => {
        const out = all.map((i) => ({ room: i, stage: H.rooms.stage[i], mode: H.rooms.mode[i], seed: H.rooms.seed[i], survived: R.intact[C.survived][i], death: DEATHS[R.intact[C.death][i]], ticks: R.intact[C.ticks][i], comfort: R.intact[C.comfort][i], excursion: R.intact[C.excursion][i], presses: R.intact[C.presses][i], energy: R.intact[C.energy][i] }));
        downloadCSV('temper-v3-regression-per-room.csv', Object.keys(out[0]).map((k) => ({ key: k })), out);
      } }, 'Download regression per-room CSV'),
      h('a', { class: 'button small', href: link('lab', { arm: 'fixed', id: 'baseline/regression', stage: 3, mode: 'remap', seed: 42, vs: bf, vsarm: 'fixed' }) }, 'Regression vs best fixed in the room lab'))));
}
