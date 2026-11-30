import {
  ARMS, DEATHS, MECHANISM, api, armColor, badge, base, binomTail, card, chart, dataTable, downloadCSV, field, fmt, h,
  legend, link, pageHead, params, seg, select, setParams, tableToggle, tt, wilson, xCategory, xValue, yValue,
} from './core.js';

const STRATA = [];
for (const s of [1, 2, 3]) for (const m of ['fixed', 'shuffled', 'remap']) STRATA.push([s, m]);

export function prepare(H) {
  const C = Object.fromEntries(H.columns.map((c, i) => [c, i]));
  const order = ['baseline/reference', 'baseline/random', 'baseline/idle'];
  const kinds = { finalist: 1, 'stage3-pass': 2, endurance: 3 };
  const rest = Object.keys(H.controllers).filter((k) => !k.startsWith('baseline/'))
    .sort((a, b) => (H.controllers[a].arm === H.controllers[b].arm ? 0 : H.controllers[a].arm === 'plastic' ? -1 : 1) || (kinds[H.controllers[a].kind] - kinds[H.controllers[b].kind]));
  const keys = [...order, ...rest];
  const short = (k) => {
    const c = H.controllers[k];
    if (c.arm === 'baseline') return c.label;
    return `${k} · ${c.kind === 'endurance' ? 'champion' : c.kind === 'stage3-pass' ? 'stage 3 pass' : c.arm === 'plastic' ? 'rewiring' : 'fixed'}`;
  };
  return { C, keys, short };
}

export function summarize(H, C, cols, idx) {
  let n = 0, surv = 0, comfort = 0, exc = 0, ticks = 0, presses = 0, energy = 0, neural = 0;
  const deaths = [0, 0, 0, 0];
  for (const i of idx) {
    n++;
    const s = cols[C.survived][i];
    surv += s; comfort += cols[C.comfort][i]; exc += cols[C.excursion][i]; ticks += cols[C.ticks][i]; presses += cols[C.presses][i];
    deaths[cols[C.death][i]]++;
    if (s) { energy += cols[C.energy][i]; neural += cols[C.neural][i]; }
  }
  const [lo, hi] = wilson(surv, n);
  return { n, survivors: surv, survival: surv / n, lo, hi, comfort: comfort / n, excursion: exc / n, ticks: ticks / n, presses: presses / n, deaths,
    energy: surv ? energy / surv : null, neural: surv ? neural / surv : null };
}

const colorFor = (H, key, t) => (H.controllers[key].arm === 'baseline' ? t.neutralMark : armColor(H.controllers[key].arm));

export async function render(root) {
  const H = await api.get('/api/heldout');
  const { C, keys, short } = prepare(H);
  const all = H.rooms.stage.map((_, i) => i);
  const p = params();

  root.append(pageHead('Held-out evaluation',
    `Locked rooms that no controller trained on: ${H.rooms.stage.length.toLocaleString('en-US')} matched rooms (${(H.rooms.stage.length / 9).toLocaleString('en-US')} batches × 3 stages × 3 panel modes), identical for every controller. The rewiring run evaluated its two finalists on these rooms itself. The fixed-wiring run stopped before held-out evaluation, so the explorer ran its six validation finalists, the stage 3 passer and the endurance champion on the same rooms.`));

  const repro = H.reproduction;
  const ok = Object.values(repro).every((r) => r.exact);
  root.append(h('div', { class: 'callout info' }, badge(ok ? 'Reproduced exactly' : 'Mismatch', ok ? 'good' : 'bad'), ' ',
    `Before adding new controllers, the explorer re-ran the rewiring finalists and the three baselines on all ${H.rooms.stage.length.toLocaleString('en-US')} rooms with the current code. Survivor counts, deaths by cause, presses and lived ticks ${ok ? 'match the original run’s locked totals exactly' : 'differ from the original totals; see Runs & data'}.`));

  // ── headline bars ──────────────────────────────────────────────────
  const stratumSel = select([['all', 'All rooms'], ...STRATA.map(([s, m]) => [`${s}/${m}`, `Stage ${s} · ${m} panel`]), ['3', 'Stage 3 (all modes)']], p.get('stratum') || 'all', (v) => { setParams({ stratum: v }); drawBars(v); });
  const survEl = h('div', { class: 'chart tall' });
  const comfEl = h('div', { class: 'chart tall' });
  const barNote = h('p', { class: 'foot' });
  root.append(card('Survival and comfort on matched rooms',
    'Bars show the mean over the selected rooms. Whiskers on survival are 95% Wilson intervals. The reference is a privileged thermostat that knows the panel mapping and the control delay; it exists to prove every room is winnable.',
    h('div', { class: 'controls' }, field('Rooms', stratumSel)),
    legend([{ label: 'Fixed-wiring controller', color: armColor('fixed'), kind: 'sw' }, { label: 'Rewiring controller', color: armColor('plastic'), kind: 'sw' }, { label: 'Baseline', color: 'var(--neutral-mark)', kind: 'sw' }]),
    h('div', { class: 'grid two' }, h('div', {}, h('h3', {}, 'Survival'), survEl), h('div', {}, h('h3', {}, 'Time in comfort'), comfEl)), barNote,
    tableToggle(() => summaryTable(H, C, keys, short, all))));
  const survChart = chart(survEl, () => ({}));
  const comfChart = chart(comfEl, () => ({}));
  function drawBars(stratum) {
    const idx = stratum === 'all' ? all : stratum === '3' ? all.filter((i) => H.rooms.stage[i] === 3)
      : all.filter((i) => `${H.rooms.stage[i]}/${H.rooms.mode[i]}` === stratum);
    const rows = keys.map((k) => ({ key: k, ...summarize(H, C, H.controllers[k].intact, idx) }));
    barNote.textContent = `${idx.length.toLocaleString('en-US')} rooms per controller.`;
    const bars = (metric, t) => ({
      ...base(t, { grid: { left: 190, right: 56, top: 6, bottom: 30 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => {
        const r = rows[q.dataIndex];
        return tt(short(r.key), [{ label: 'Survival', value: `${fmt.pct(r.survival)} (${r.survivors.toLocaleString('en-US')}/${r.n.toLocaleString('en-US')})` }, { label: '95% interval', value: `${fmt.pct(r.lo)}–${fmt.pct(r.hi)}` }, { label: 'Comfort', value: fmt.pct(r.comfort) }, { label: 'Mean excursion', value: fmt.num(r.excursion) + ' °C' }, { label: 'Mean ticks lived', value: fmt.num(r.ticks, 1) }]);
      } },
      xAxis: xValue(t, { min: 0, max: metric === 'survival' ? 1 : null, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', data: rows.map((r) => short(r.key)), inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      series: [
        { type: 'bar', barWidth: 14, data: rows.map((r) => ({ value: r[metric], itemStyle: { color: colorFor(H, r.key, t), borderRadius: [0, 4, 4, 0] } })),
          label: { show: true, position: 'right', color: t.text1, fontSize: 11, formatter: (q) => fmt.pct(q.value), distance: metric === 'survival' ? 12 : 5 } },
        metric === 'survival' ? { type: 'custom', silent: true, data: rows.map((r, i) => [r.lo, r.hi, i]), renderItem: (pp, api) => {
          const a = api.coord([api.value(0), api.value(2)]), b = api.coord([api.value(1), api.value(2)]);
          const style = { stroke: t.text1, lineWidth: 1.2 };
          return { type: 'group', children: [{ type: 'line', shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style }, { type: 'line', shape: { x1: a[0], y1: a[1] - 4, x2: a[0], y2: a[1] + 4 }, style }, { type: 'line', shape: { x1: b[0], y1: b[1] - 4, x2: b[0], y2: b[1] + 4 }, style }] };
        } } : null,
      ].filter(Boolean),
    });
    survChart.render((t) => bars('survival', t));
    comfChart.render((t) => bars('comfort', t));
  }
  drawBars(p.get('stratum') || 'all');

  // ── heatmap ────────────────────────────────────────────────────────
  const heatEl = h('div', { class: 'chart', style: { height: '420px' } });
  let heatMetric = 'survival';
  const heatChart = { r: null };
  root.append(card('Where controllers fail: stage × panel mode',
    'Each cell is one controller on one room stratum (576 rooms per cell). Stage 2 adds outdoor swings and a control delay. Stage 3 adds master power and a vent that may start off. In a shuffled panel the buttons are assigned randomly at birth; in a remapped panel they move at tick 48.',
    h('div', { class: 'controls' }, field('Metric', seg([['survival', 'Survival'], ['comfort', 'Comfort'], ['ticks', 'Mean ticks lived'], ['excursion', 'Mean excursion']], heatMetric, (v) => { heatMetric = v; drawHeat(); }))), heatEl));
  heatChart.r = chart(heatEl, () => ({}));
  function drawHeat() {
    const cells = [];
    keys.forEach((k, x) => STRATA.forEach(([s, m], y) => {
      const idx = all.filter((i) => H.rooms.stage[i] === s && H.rooms.mode[i] === m);
      const r = summarize(H, C, H.controllers[k].intact, idx);
      cells.push([x, y, +r[heatMetric].toFixed(4)]);
    }));
    const vals = cells.map((c) => c[2]);
    const isPct = heatMetric === 'survival' || heatMetric === 'comfort';
    const f = isPct ? (v) => fmt.pct(v, 0) : (v) => fmt.num(v, 1);
    const vmin = heatMetric === 'excursion' ? Math.min(...vals) : 0;
    const vmax = isPct ? 1 : Math.max(...vals);
    heatChart.r.render((t) => ({
      ...base(t, { grid: { left: 130, right: 80, top: 10, bottom: 110 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(`${short(keys[q.value[0]])}`, [{ label: `Stage ${STRATA[q.value[1]][0]} · ${STRATA[q.value[1]][1]}`, value: isPct ? fmt.pct(q.value[2]) : fmt.num(q.value[2], 2) }]) },
      xAxis: xCategory(t, keys.map(short), { axisLabel: { color: t.text2, rotate: 38, interval: 0, fontSize: 11 } }),
      yAxis: { type: 'category', data: STRATA.map(([s, m]) => `Stage ${s} · ${m}`), inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      visualMap: { min: vmin, max: vmax, orient: 'vertical', right: 4, top: 'middle', itemHeight: 160, itemWidth: 10,
        text: [isPct ? '100%' : fmt.num(vmax, 1), heatMetric === 'excursion' ? fmt.num(vmin, 1) : '0'], textStyle: { color: t.text2, fontSize: 11 }, calculable: false,
        inRange: { color: [t.seq[0], t.seq[2], t.seq[4], t.seq[6], t.seq[7]] } },
      series: [{ type: 'heatmap', itemStyle: { borderColor: t.surface1, borderWidth: 2 },
        data: cells.map((c) => ({ value: c, label: { color: (t.dark ? (c[2] - vmin) / (vmax - vmin || 1) < 0.6 : (c[2] - vmin) / (vmax - vmin || 1) > 0.55) ? '#ffffff' : (t.dark ? '#0b0b0b' : '#191919') } })),
        label: { show: true, fontSize: 10.5, formatter: (q) => f(q.value[2]) },
        emphasis: { itemStyle: { borderColor: t.text1, borderWidth: 1 } } }],
    }));
  }
  drawHeat();

  // ── outcomes ───────────────────────────────────────────────────────
  const outEl = h('div', { class: 'chart tall' });
  root.append(card('How lifetimes end',
    'Share of all rooms ending in survival or in each cause of death. Lethal deaths happen the moment the room reaches 10 °C or 42 °C. Cumulative injury drains health while the room sits outside 18–32 °C.',
    legend(DEATHS.map((d, i) => ({ label: d, color: `var(--series-${i + 1})`, kind: 'sw' }))), outEl));
  chart(outEl, (t) => {
    const rows = keys.map((k) => ({ key: k, ...summarize(H, C, H.controllers[k].intact, all) }));
    return {
      ...base(t, { grid: { left: 190, right: 20, top: 6, bottom: 30 } }),
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...base(t).tooltip, formatter: (ps) => tt(short(rows[ps[0].dataIndex].key), ps.map((q) => ({ color: t.series[q.seriesIndex], label: DEATHS[q.seriesIndex], value: `${fmt.pct(q.value)} (${rows[q.dataIndex].deaths[q.seriesIndex].toLocaleString('en-US')})` }))) },
      xAxis: xValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', data: rows.map((r) => short(r.key)), inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      series: DEATHS.map((d, j) => ({ type: 'bar', name: d, stack: 'o', barWidth: 16, data: rows.map((r) => r.deaths[j] / r.n), itemStyle: { color: t.series[j], borderColor: t.surface1, borderWidth: 1 } })),
    };
  });

  // ── room features ──────────────────────────────────────────────────
  const featEl = h('div', { class: 'chart tall' });
  const featLegend = h('div');
  const FEATS = {
    warm: ['Outdoor side', (v) => (v > 0 ? 'warm room' : 'cold room')],
    delay: ['Control delay', (v) => (v === 0 ? 'no delay (stage 1)' : `${v}-tick delay`)],
    power0: ['Master power at birth (stage 3)', (v, i) => (H.rooms.stage[i] < 3 ? null : v ? 'power on' : 'power off')],
    vent0: ['Vent at birth (stage 3)', (v, i) => (H.rooms.stage[i] < 3 ? null : v ? 'vent open' : 'vent closed')],
    mode: ['Panel mode', (v) => v],
    stage: ['Stage', (v) => `stage ${v}`],
  };
  let feat = p.get('feature') || 'power0', featMetric = 'survival';
  root.append(card('Which room conditions kill controllers',
    'The same rooms, split by a property fixed at birth. Bar colour follows the condition value, not the controller.',
    h('div', { class: 'controls' }, field('Split rooms by', select(Object.entries(FEATS).map(([k, [l]]) => [k, l]), feat, (v) => { feat = v; setParams({ feature: v }); drawFeat(); })),
      field('Metric', seg([['survival', 'Survival'], ['comfort', 'Comfort']], featMetric, (v) => { featMetric = v; drawFeat(); }))), featLegend, featEl));
  const featChart = chart(featEl, () => ({}));
  function drawFeat() {
    const [, label] = FEATS[feat];
    const groups = new Map();
    H.rooms[feat].forEach((v, i) => { const g = label(v, i); if (g == null) return; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(i); });
    const names = [...groups.keys()].sort();
    featLegend.replaceChildren(legend(names.map((n, j) => ({ label: `${n} (${groups.get(n).length.toLocaleString('en-US')} rooms)`, color: `var(--series-${j + 1})`, kind: 'sw' }))));
    featChart.render((t) => ({
      ...base(t, { grid: { left: 190, right: 50, top: 6, bottom: 30 } }),
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...base(t).tooltip, formatter: (ps) => tt(short(keys[ps[0].dataIndex]), ps.map((q) => ({ color: t.series[q.seriesIndex], label: q.seriesName, value: fmt.pct(q.value) }))) },
      xAxis: xValue(t, { min: 0, max: featMetric === 'survival' ? 1 : null, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', data: keys.map(short), inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      series: names.map((n, j) => ({ type: 'bar', name: n, barWidth: Math.max(4, 18 / names.length + 3), barGap: '15%',
        data: keys.map((k) => +summarize(H, C, H.controllers[k].intact, groups.get(n))[featMetric].toFixed(4)), itemStyle: { color: t.series[j], borderRadius: [0, 3, 3, 0] } })),
    }));
  }
  drawFeat();

  // ── paired comparison ──────────────────────────────────────────────
  const opts = keys.map((k) => [k, short(k)]);
  let A = p.get('a') || keys.find((k) => H.controllers[k].kind === 'endurance') || keys[3];
  let B = p.get('b') || keys.find((k) => H.controllers[k].arm === 'plastic') || keys[0];
  const pairBox = h('div');
  root.append(card('Head to head on matched rooms',
    'Pick any two controllers. Each room is identical for both, so their outcomes pair up. The exact McNemar test asks whether rooms that only one of them survives fall more often to one side than chance would predict.',
    h('div', { class: 'controls' }, field('Controller A', select(opts, A, (v) => { A = v; drawPair(); })), field('Controller B', select(opts, B, (v) => { B = v; drawPair(); }))), pairBox));
  function drawPair() {
    setParams({ a: A, b: B });
    const a = H.controllers[A].intact, b = H.controllers[B].intact;
    let both = 0, onlyA = 0, onlyB = 0, none = 0, dComfort = 0;
    const diff = [];
    for (const i of all) {
      const sa = a[C.survived][i], sb = b[C.survived][i];
      if (sa && sb) both++; else if (sa) { onlyA++; diff.push([i, 'A']); } else if (sb) { onlyB++; diff.push([i, 'B']); } else none++;
      dComfort += a[C.comfort][i] - b[C.comfort][i];
    }
    const pval = binomTail(onlyA, onlyA + onlyB);
    const grid = h('table', { class: 'data', style: { maxWidth: '520px' } },
      h('thead', {}, h('tr', {}, h('th', {}, ''), h('th', { class: 'num' }, 'B survives'), h('th', { class: 'num' }, 'B dies'))),
      h('tbody', {}, h('tr', {}, h('th', {}, 'A survives'), h('td', { class: 'num' }, both.toLocaleString('en-US')), h('td', { class: 'num' }, h('b', {}, onlyA.toLocaleString('en-US')))),
        h('tr', {}, h('th', {}, 'A dies'), h('td', { class: 'num' }, h('b', {}, onlyB.toLocaleString('en-US'))), h('td', { class: 'num' }, none.toLocaleString('en-US')))));
    const n = all.length;
    const lab = (i, who) => link('lab', { arm: H.controllers[who === 'A' ? A : B].arm === 'baseline' ? 'fixed' : H.controllers[who === 'A' ? A : B].arm, id: who === 'A' ? A : B, stage: H.rooms.stage[i], mode: H.rooms.mode[i], seed: H.rooms.seed[i], vs: who === 'A' ? B : A, vsarm: H.controllers[who === 'A' ? B : A].arm === 'baseline' ? 'fixed' : H.controllers[who === 'A' ? B : A].arm });
    pairBox.replaceChildren(
      h('div', { class: 'stats' },
        h('div', { class: 'stat' }, h('div', { class: 'label' }, 'Survival difference (A − B)'), h('div', { class: 'value' }, fmt.pp(100 * (onlyA - onlyB) / n)), h('div', { class: 'sub' }, `${onlyA} rooms only A survives, ${onlyB} only B`)),
        h('div', { class: 'stat' }, h('div', { class: 'label' }, 'Comfort difference (A − B)'), h('div', { class: 'value' }, fmt.pp(100 * dComfort / n)), h('div', { class: 'sub' }, 'mean over matched rooms')),
        h('div', { class: 'stat' }, h('div', { class: 'label' }, 'Exact McNemar p'), h('div', { class: 'value' }, pval < 1e-4 ? pval.toExponential(1) : pval.toFixed(4)), h('div', { class: 'sub' }, 'two-sided, on discordant rooms'))),
      grid,
      h('h3', {}, `Rooms where exactly one survives (first 60 of ${diff.length})`),
      h('div', { class: 'chips-list' }, diff.slice(0, 60).map(([i, who]) => h('a', { href: lab(i, who), title: `Room ${i}: stage ${H.rooms.stage[i]} ${H.rooms.mode[i]}, ${H.rooms.warm[i] > 0 ? 'warm' : 'cold'}, delay ${H.rooms.delay[i]}` }, `#${i} s${H.rooms.stage[i]} ${H.rooms.mode[i].slice(0, 3)} → ${who}`))),
      h('p', { class: 'foot' }, 'Each link opens that room in the room lab, with both controllers run side by side.'));
  }
  drawPair();

  // ── interventions ──────────────────────────────────────────────────
  root.append(interventionsCard(H, C, keys, short));
}

function summaryTable(H, C, keys, short, all) {
  const rows = keys.map((k) => ({ key: k, label: short(k), ...summarize(H, C, H.controllers[k].intact, all) }));
  const cols = [
    { key: 'label', label: 'Controller' }, { key: 'n', label: 'Rooms', num: true, fmt: fmt.int },
    { key: 'survival', label: 'Survival', num: true, fmt: (v) => fmt.pct(v) }, { key: 'lo', label: '95% low', num: true, fmt: (v) => fmt.pct(v) }, { key: 'hi', label: '95% high', num: true, fmt: (v) => fmt.pct(v) },
    { key: 'comfort', label: 'Comfort', num: true, fmt: (v) => fmt.pct(v) }, { key: 'excursion', label: 'Excursion °C', num: true, fmt: (v) => fmt.num(v) },
    { key: 'ticks', label: 'Mean ticks', num: true, fmt: (v) => fmt.num(v, 1) }, { key: 'presses', label: 'Presses / room', num: true, fmt: (v) => fmt.num(v, 1) },
    { key: 'neural', label: 'Neural cost¹', num: true, fmt: fmt.int }, { key: 'energy', label: 'Device energy¹', num: true, fmt: (v) => fmt.num(v, 1) },
  ];
  return h('div', {}, dataTable(cols, rows),
    h('p', { class: 'foot' }, '¹ Averaged over surviving rooms only, as in the original report.'),
    h('button', { class: 'small', onclick: () => downloadCSV('temper-v3-heldout-summary.csv', cols, rows) }, 'Download CSV'),
    ' ',
    h('button', { class: 'small', onclick: () => {
      const rows2 = [];
      H.rooms.stage.forEach((_, i) => { for (const k of keys) { const c = H.controllers[k].intact; rows2.push({ room: i, batch: H.rooms.batch[i], stage: H.rooms.stage[i], mode: H.rooms.mode[i], seed: H.rooms.seed[i], controller: k, survived: c[C.survived][i], death: DEATHS[c[C.death][i]], ticks: c[C.ticks][i], comfort: c[C.comfort][i], excursion: c[C.excursion][i], energy: c[C.energy][i], neural: c[C.neural][i], presses: c[C.presses][i] }); } });
      downloadCSV('temper-v3-heldout-per-room.csv', Object.keys(rows2[0]).map((k) => ({ key: k })), rows2);
    } }, 'Download per-room CSV'));
}

function interventionsCard(H, C, keys, short) {
  const paired = H.paired_rooms;
  const rows = [];
  for (const k of keys) {
    const c = H.controllers[k];
    if (!c.paired) continue;
    const base = c.intact;
    for (const [cond, cols] of Object.entries(c.paired)) {
      let ds = 0, dc = 0, changed = 0, flips = 0;
      for (let i = 0; i < paired; i++) {
        ds += base[C.survived][i] - cols[C.survived][i];
        dc += base[C.comfort][i] - cols[C.comfort][i];
        if (base[C.survived][i] !== cols[C.survived][i]) flips++;
        if (base[C.survived][i] !== cols[C.survived][i] || base[C.ticks][i] !== cols[C.ticks][i] || base[C.comfort][i] !== cols[C.comfort][i] || base[C.presses][i] !== cols[C.presses][i]) changed++;
      }
      let orig = null;
      const om = H.original.metrics;
      if (om[`${k}/intact`] && om[`${k}/${cond}`]) {
        orig = { ds: 100 * (om[`${k}/intact`].all.survival - om[`${k}/${cond}`].all.survival), dc: 100 * (om[`${k}/intact`].all.comfort - om[`${k}/${cond}`].all.comfort) };
      }
      rows.push({ key: k, label: short(k), arm: c.arm, cond, mech: MECHANISM[cond], ds: 100 * ds / paired, dc: 100 * dc / paired, changed, flips, orig });
    }
  }
  const el = h('div', { class: 'chart', style: { height: Math.max(320, rows.length * 22 + 60) + 'px' } });
  const c = card('Which mechanisms matter: paired ablations',
    `Each controller was re-run on the first ${paired.toLocaleString('en-US')} held-out rooms with one mechanism switched off. A positive difference means having the mechanism helped (intact minus ablated). “Rooms changed” counts rooms where survival, lifetime, comfort or the press count differed at all. Under fixed wiring the rewiring rule is never used, so live rewiring does not apply there.`,
    legend([{ label: 'Fixed-wiring controller', color: armColor('fixed'), kind: 'sw' }, { label: 'Rewiring controller', color: armColor('plastic'), kind: 'sw' }]), el,
    dataTable([
      { key: 'label', label: 'Controller' }, { key: 'mech', label: 'Mechanism switched off' },
      { key: 'ds', label: 'Δ survival', num: true, fmt: (v) => fmt.pp(v) }, { key: 'dc', label: 'Δ comfort', num: true, fmt: (v) => fmt.pp(v) },
      { key: 'changed', label: `Rooms changed (of ${paired})`, num: true }, { key: 'flips', label: 'Survival flips', num: true },
      { key: 'origds', label: 'Original Δ survival (5,184 rooms)', num: true, sort: (r) => r.orig?.ds, render: (r) => (r.orig ? fmt.pp(r.orig.ds) : '—') },
      { key: 'origdc', label: 'Original Δ comfort', num: true, sort: (r) => r.orig?.dc, render: (r) => (r.orig ? fmt.pp(r.orig.dc) : '—') },
    ], rows, { sortable: true }));
  setTimeout(() => chart(el, (t) => ({
    ...base(t, { grid: { left: 300, right: 60, top: 8, bottom: 30 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const r = rows[q.dataIndex]; return tt(`${r.label} · ${r.mech}`, [{ label: 'Δ survival', value: fmt.pp(r.ds) }, { label: 'Δ comfort', value: fmt.pp(r.dc) }, { label: 'Rooms changed', value: `${r.changed} of ${paired}` }]); } },
    xAxis: xValue(t, { name: 'Survival difference, intact − ablated (pp)', axisLabel: { color: t.text2, formatter: (v) => (v > 0 ? '+' : '') + v } }),
    yAxis: { type: 'category', data: rows.map((r) => `${r.label} · ${r.mech}`), inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
    series: [{ type: 'bar', barWidth: 10, data: rows.map((r) => ({ value: +r.ds.toFixed(3), itemStyle: { color: armColor(r.arm), borderRadius: r.ds >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3] } })),
      label: { show: true, position: 'right', color: t.text2, fontSize: 10.5, formatter: (q) => (rows[q.dataIndex].changed === 0 ? 'no room changed' : fmt.pp(q.value, 1)) },
      markLine: { symbol: 'none', silent: true, lineStyle: { color: t.axis, width: 1 }, label: { show: false }, data: [{ xAxis: 0 }] } }],
  })));
  return c;
}
