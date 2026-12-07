import {
  ARMS, CONDITIONS, DEVICES, SENSES, api, armColor, base, card, chart, dataTable, field, fmt, h, legend, line, link,
  pageHead, params, select, setParams, stat, tt, xValue, yValue, zoom, errorBox, badge,
} from './core.js';

const TYPE_ORDER = ['sensory_relay', 'excitatory_association', 'inhibitory_interneuron', 'disinhibitory_interneuron', 'neuromodulatory_neuron', 'retired', 'output_projection'];
const TYPE_LABEL = { sensory_relay: 'Sensory input', excitatory_association: 'Association', inhibitory_interneuron: 'Inhibitory', disinhibitory_interneuron: 'Disinhibitory', neuromodulatory_neuron: 'Neuromodulatory', retired: 'Retired during life', output_projection: 'Motor output (button)' };
export const TYPE_COLOR = { sensory_relay: 'var(--neutral-strong)', excitatory_association: 'var(--series-1)', inhibitory_interneuron: 'var(--series-2)', disinhibitory_interneuron: 'var(--series-3)', neuromodulatory_neuron: 'var(--series-4)', retired: 'var(--text-3)', output_projection: 'var(--text-1)' };
const cssv = (v) => (v.startsWith('var(') ? getComputedStyle(document.documentElement).getPropertyValue(v.slice(4, -1)).trim() : v);

export function pickList(summary) {
  const fixed = summary.runs.fixed.archive.map((p) => [`fixed|${p.id}`, `${p.id} · fixed finalist`]);
  const plastic = summary.runs.plastic.archive.map((p) => [`plastic|${p.id}`, `${p.id} · rewiring finalist`]);
  return [
    ['Fixed wiring', [[`fixed|${summary.champion.id}`, `${summary.champion.id} · endurance champion`], [`fixed|${summary.passer.id}`, `${summary.passer.id} · stage 3 pass`], ...fixed]],
    ['Live rewiring', plastic],
    ['Baselines', [['fixed|baseline/regression', 'ridge regression (learned linear policy)'], ['fixed|baseline/reference', 'reference thermostat (knows mapping)'], ['fixed|baseline/random', 'random presses'], ['fixed|baseline/idle', 'idle (never presses)']]],
  ];
}

export async function render(root) {
  const summary = await api.get('/api/summary');
  const p = params();
  const state = {
    arm: p.get('arm') || 'fixed', id: p.get('id') || summary.champion.id, condition: p.get('condition') || 'intact',
    stage: p.get('stage') || '3', mode: p.get('mode') || 'remap', seed: p.get('seed') || '42', max: p.get('max') || '600',
    vs: p.get('vs') || '', vsarm: p.get('vsarm') || 'fixed',
  };
  root.append(pageHead('Room lab',
    'Run any controller in any room with the project’s own simulator. That covers finalists, champions, generation elites, and any of the roughly 366,000 evaluated controllers by ID (rebuilt from lineage snapshots). The explorer checks its instrumented simulator against the canonical lifetime function before computing any cache. Results here are new simulations, not stored run data.'));

  const picks = pickList(summary);
  const pickSel = select([['', 'Quick pick…'], ...picks], '', (v) => { if (!v) return; const [a, i] = v.split('|'); armSel.value = a; idIn.value = i; });
  const armSel = select(Object.entries(ARMS).map(([k, a]) => [k, a.label]), state.arm, () => {});
  const idIn = h('input', { type: 'text', value: state.id, size: 18, spellcheck: 'false', 'aria-label': 'Controller ID' });
  const condSel = select(Object.entries(CONDITIONS), state.condition, () => {});
  const stageSel = select([['1', 'Stage 1 · AC, heater, light'], ['2', 'Stage 2 · + weather, delay'], ['3', 'Stage 3 · + power, vent'], ['4', 'Stage 4 · stage 3 room, no time limit']], state.stage, (v) => { maxIn.disabled = v !== '4'; });
  const modeSel = select([['fixed', 'Fixed panel'], ['shuffled', 'Shuffled at birth'], ['remap', 'Remapped at tick 48']], state.mode, () => {});
  const seedIn = h('input', { type: 'text', value: state.seed, size: 22, spellcheck: 'false' });
  const maxIn = h('input', { type: 'number', value: state.max, min: 10, max: 20000, step: 100, style: { width: '96px' }, disabled: state.stage !== '4' });
  const vsSel = select([['', 'None'], ...picks], state.vs ? `${state.vsarm}|${state.vs}` : '', () => {});
  if (state.vs && vsSel.value !== `${state.vsarm}|${state.vs}`) {
    vsSel.append(h('option', { value: `${state.vsarm}|${state.vs}`, selected: true }, `${state.vs} · ${ARMS[state.vsarm]?.short || state.vsarm}`));
  }
  const runBtn = h('button', { class: 'primary', type: 'submit' }, 'Run room');
  const form = h('form', { class: 'controls' },
    field('Quick pick', pickSel), field('Arm', armSel), field('Controller ID or baseline/…', idIn), field('Condition', condSel),
    field('Stage', stageSel), field('Panel', modeSel), field('Room seed (number or any text)', h('div', { class: 'row' }, seedIn,
      h('button', { type: 'button', class: 'small', onclick: () => { seedIn.value = String(Math.floor(Math.random() * 2 ** 31)); } }, 'Random'))),
    field('Tick cap (stage 4)', maxIn), field('Compare with', vsSel), runBtn);
  root.append(card(null, null, form, h('p', { class: 'foot' }, 'Held-out and stage 4 pages link here with their exact room seeds. Under fixed wiring, rewiring-rule conditions behave like intact.')));
  const out = h('div');
  root.append(out);

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const [va, vi] = (vsSel.value || '|').split('|');
    Object.assign(state, { arm: armSel.value, id: idIn.value.trim(), condition: condSel.value, stage: stageSel.value, mode: modeSel.value, seed: seedIn.value.trim(), max: maxIn.value, vs: vi || '', vsarm: va || 'fixed' });
    setParams(state);
    run();
  });

  async function run() {
    runBtn.disabled = true;
    out.style.opacity = 0.55;
    const req = (arm, id) => api.post('/api/simulate', { arm, id, condition: id.startsWith('baseline/') ? 'intact' : state.condition, stage: +state.stage, mode: state.mode, seed: state.seed, max_ticks: +state.max });
    try {
      const [a, b] = await Promise.all([req(state.arm, state.id), state.vs ? req(state.vsarm, state.vs) : null]);
      out.replaceChildren(...renderResult(a, b));
    } catch (err) {
      out.replaceChildren(errorBox(err));
    } finally {
      runBtn.disabled = false;
      out.style.opacity = 1;
    }
  }
  run();
}

function outcome(r) {
  if (r.stage === 4 && !r.ended) return `Alive at cap (${fmt.int(r.ticks)} ticks)`;
  if (r.death) return `Died at tick ${r.ticks}`;
  return 'Survived';
}

function tiles(r, label) {
  const sum = (o) => Object.values(o || {}).reduce((a, b) => a + b, 0);
  return h('div', {},
    h('div', { class: 'row', style: { margin: '2px 0 8px' } }, h('strong', {}, label), r.id.startsWith('baseline/') ? badge(r.id === 'baseline/regression' ? 'ridge regression' : 'baseline') : r.fixed_wiring ? badge('fixed wiring') : badge('live rewiring'), r.condition !== 'intact' && !r.id.startsWith('baseline/') && badge(CONDITIONS[r.condition] || r.condition)),
    h('div', { class: 'stats' },
      stat('Outcome', outcome(r), r.death ? r.death.replace('_', ' ') : `${r.ticks} ticks`),
      stat('Time in comfort', fmt.pct(r.comfort), 'of scheduled ticks'),
      stat('Mean excursion', fmt.num(r.excursion) + ' °C', 'outside 23–25 °C'),
      stat('Presses', fmt.int(r.presses), `${fmt.num(r.energy, 1)} device energy`),
      r.columns.includes('spikes') && stat('Neural cost', fmt.int(r.neural_cost), `${fmt.int(r.resources.spikes || 0)} spikes`),
      r.columns.includes('spikes') && stat('Live edits', fmt.int(sum(r.edits)), r.transfer ? 'adopted teacher rule at tick 48' : 'no rule exchange'),
    ));
}

function renderResult(a, b) {
  const ca = Object.fromEntries(a.columns.map((c, i) => [c, i]));
  const cb = b ? Object.fromEntries(b.columns.map((c, i) => [c, i])) : null;
  const neutral = () => cssv('var(--neutral-strong)');
  const parts = [];
  const head = card(null, null,
    h('div', { class: 'row' }, h('span', { class: 'muted' }, `Stage ${a.stage} · ${a.mode} panel · seed ${a.seed} · control delay ${a.initial.delay} · ${a.initial.warm > 0 ? 'warm' : 'cold'} outdoors · starts at ${a.initial.temperature.toFixed(1)} °C`), h('span', { class: 'spacer' }),
      h('button', { class: 'small', onclick: () => { const blob = new Blob([JSON.stringify(b ? { a, b } : a, null, 1)], { type: 'application/json' }); const l = h('a', { href: URL.createObjectURL(blob), download: `temper-room-${a.id.replace('/', '-')}-${a.seed}.json` }); document.body.append(l); l.click(); l.remove(); } }, 'Download trace JSON')),
    h('div', { class: b ? 'grid two' : '' }, tiles(a, `${a.id}${a.id.startsWith('baseline') ? '' : ' · ' + ARMS[a.arm].label}`), b && tiles(b, `${b.id}${b.id.startsWith('baseline') ? '' : ' · ' + ARMS[b.arm].label} (compare)`)));
  parts.push(head);

  const mapAt = (r, tick) => { let m = r.mappings[0].mapping; for (const e of r.mappings) if (e.tick < tick) m = e.mapping; return m; };
  const remap = a.remap_tick;
  const xmax = Math.max(a.ticks, b ? b.ticks : 0);
  const xa = (t, name) => xValue(t, { min: 0, max: Math.max(10, xmax), name });
  const remapLine = (t) => (remap ? { symbol: 'none', silent: true, lineStyle: { color: t.axis, width: 1 }, label: { color: t.text2, fontSize: 11, formatter: 'panel remaps' }, data: [{ xAxis: remap }] } : undefined);

  // temperature
  const tEl = h('div', { class: 'chart' });
  parts.push(card('Room temperature', null, legend([
    { label: `${a.id}`, color: a.id === 'baseline/regression' ? 'var(--series-5)' : armColor(a.id.startsWith('baseline') ? 'x' : a.arm) },
    b && { label: `${b.id} (compare)`, color: neutral() },
    { label: 'Outdoor temperature', color: 'var(--text-3)' },
    { label: 'Comfort 23–25 °C', color: 'var(--band-comfort)', kind: 'band' }, { label: 'Safe 18–32 °C', color: 'var(--band-safe)', kind: 'band' },
  ].filter(Boolean)), tEl));
  const colA = () => (a.id === 'baseline/regression' ? getComputedStyle(document.documentElement).getPropertyValue('--series-5').trim() : armColor(a.id.startsWith('baseline') ? 'x' : a.arm));
  setTimeout(() => chart(tEl, (t) => ({
    ...base(t, { grid: { left: 52, right: 24, top: 16, bottom: 70 } }), xAxis: xa(t, 'Tick'), yAxis: yValue(t, { scale: true, name: '°C' }), dataZoom: zoom(t),
    tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Tick ${ps[0].value[0]}`, ps.map((q) => ({ color: q.seriesId === 'a' ? colA() : q.seriesId === 'b' ? neutral() : t.text3, label: q.seriesId === 'a' ? a.id : q.seriesId === 'b' ? b.id : 'Outdoor', value: q.value[1].toFixed(2) + ' °C' }))) },
    series: [
      line('Outdoor', a.rows.map((r) => [r[ca.tick], r[ca.ambient]]), t.text3, { id: 'amb', lineStyle: { width: 1, color: t.text3 } }),
      line(a.id, a.rows.map((r) => [r[ca.tick], r[ca.temperature]]), colA(), { id: 'a',
        markArea: { silent: true, data: [[{ yAxis: 23, itemStyle: { color: t.bandComfort } }, { yAxis: 25 }], [{ yAxis: 18, itemStyle: { color: t.bandSafe } }, { yAxis: 32 }]] }, markLine: remapLine(t) }),
      b && line(b.id, b.rows.map((r) => [r[cb.tick], r[cb.temperature]]), neutral(), { id: 'b' }),
    ].filter(Boolean),
  }), { group: 'lab' }));

  // health
  const hEl = h('div', { class: 'chart short' });
  parts.push(card('Health and impairment', 'Health falls while the room is outside 18–32 °C and recovers inside it. Impairment is the chance that any proposed spike is suppressed, up to 65% at zero health.', hEl));
  setTimeout(() => chart(hEl, (t) => ({
    ...base(t, { grid: { left: 52, right: 24, top: 10, bottom: 28 } }), xAxis: xa(t), yAxis: yValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }), dataZoom: [{ type: 'inside', filterMode: 'none' }],
    tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Tick ${ps[0].value[0]}`, ps.map((q) => ({ color: q.color, label: q.seriesName, value: fmt.pct(q.value[1], 1) }))) },
    series: [
      line(`${a.id} health`, a.rows.map((r) => [r[ca.tick], r[ca.health]]), colA(), { id: 'ah' }),
      line(`${a.id} impairment`, a.rows.map((r) => [r[ca.tick], r[ca.impairment]]), colA(), { id: 'ai', lineStyle: { width: 1, color: colA(), opacity: 0.45 } }),
      b && line(`${b.id} health`, b.rows.map((r) => [r[cb.tick], r[cb.health]]), neutral(), { id: 'bh' }),
    ].filter(Boolean),
  }), { group: 'lab' }));

  // devices + presses
  const dEl = h('div', { class: 'chart', style: { height: '230px' } });
  parts.push(card(`Panel: devices and presses · ${a.id}`, 'Bars show when each device is switched on (the heater only heats with master power on; the AC only cools with power on and the vent open). Dots mark physical button presses, labelled with the device that button controlled at that moment. Commands land after the room’s control delay.', dEl));
  setTimeout(() => chart(dEl, (t) => {
    const segs = [];
    DEVICES.forEach((dev, di) => {
      let start = null;
      a.rows.forEach((r, i) => {
        const on = (r[ca.devices] >> di) & 1;
        if (on && start == null) start = r[ca.tick] - 1;
        if ((!on || i === a.rows.length - 1) && start != null) { segs.push([start, on ? r[ca.tick] : r[ca.tick] - 1, di]); start = null; }
      });
    });
    const presses = a.rows.filter((r) => r[ca.button] >= 0).map((r) => { const dev = mapAt(a, r[ca.tick])[r[ca.button]]; return [r[ca.tick] - 0.5, DEVICES.indexOf(dev), r[ca.button], dev]; });
    return {
      ...base(t, { grid: { left: 64, right: 24, top: 8, bottom: 28 } }), xAxis: xa(t),
      yAxis: { type: 'category', data: DEVICES, inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
      dataZoom: [{ type: 'inside', filterMode: 'none' }],
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => q.seriesId === 'press' ? tt(`Tick ${Math.round(q.value[0] + 0.5)}`, [{ label: 'Pressed button', value: q.value[2] }, { label: 'Controls', value: q.value[3] }]) : tt(DEVICES[q.value[2]], [{ label: 'On during ticks', value: `${q.value[0] + 1}–${q.value[1]}` }]) },
      series: [
        { type: 'custom', id: 'dev', data: segs, encode: { x: [0, 1], y: 2 }, renderItem: (pp, api) => {
          const s = api.coord([api.value(0), api.value(2)]), e = api.coord([api.value(1), api.value(2)]);
          const hgt = api.size([0, 1])[1] * 0.5;
          const rect = echarts.graphic.clipRectByRect({ x: s[0], y: s[1] - hgt / 2, width: Math.max(1, e[0] - s[0]), height: hgt }, { x: pp.coordSys.x, y: pp.coordSys.y, width: pp.coordSys.width, height: pp.coordSys.height });
          return rect && { type: 'rect', shape: { ...rect, r: 2 }, style: { fill: t.seq[3], opacity: 0.9 } };
        } },
        { type: 'scatter', id: 'press', data: presses, symbolSize: 9, itemStyle: { color: t.text1, borderColor: t.surface1, borderWidth: 2 }, z: 5 },
      ],
    };
  }, { group: 'lab' }));

  for (const r of [a, b].filter((x) => x && x.columns.includes('q'))) parts.push(qCard(r, xa));
  if (a.columns.includes('spikes')) {
    // raster
    const names = a.neurons;
    const types = names.map((n) => (n.startsWith('in') && /^in\d+$/.test(n) ? 'sensory_relay' : /^out\d+$/.test(n) ? 'output_projection' : a.neuron_types[n] || 'retired'));
    const order = names.map((n, i) => i).sort((x, y) => (TYPE_ORDER.indexOf(types[x]) - TYPE_ORDER.indexOf(types[y])) || (names[x].localeCompare(names[y], undefined, { numeric: true })));
    const row = new Map(order.map((idx, r) => [idx, r]));
    const label = (idx) => { const n = names[idx]; if (/^in\d+$/.test(n)) return SENSES[+n.slice(2)]; if (/^out\d+$/.test(n)) return `button ${n.slice(3)}`; return n; };
    const pts = [];
    for (const r of a.rows) for (const s of r[ca.spikes]) pts.push([r[ca.tick], row.get(s), s]);
    const rEl = h('div', { class: 'chart', style: { height: Math.max(360, order.length * 13 + 60) + 'px' } });
    const presentTypes = TYPE_ORDER.filter((tp) => types.includes(tp));
    parts.push(card(`Spike raster · ${a.id}`, 'Each dot is a neuron that fired during one of the tick’s two neural updates. Sensory rows are the encoded senses. A spike on a button row is a vote for that button; ties are broken by a seeded draw, and the motor cooldown spaces presses out.',
      legend(presentTypes.map((tp) => ({ label: TYPE_LABEL[tp], color: TYPE_COLOR[tp], kind: 'dot' }))), rEl));
    setTimeout(() => chart(rEl, (t) => ({
      ...base(t, { grid: { left: 110, right: 24, top: 8, bottom: 30 } }), xAxis: xa(t),
      yAxis: { type: 'category', data: order.map(label), inverse: true, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 10.5, interval: 0 }, splitLine: { show: false } },
      dataZoom: [{ type: 'inside', filterMode: 'none', xAxisIndex: 0 }],
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(`Tick ${q.value[0]}`, [{ label: label(q.value[2]), value: TYPE_LABEL[types[q.value[2]]] }]) },
      series: [{ type: 'scatter', data: pts.map((p) => ({ value: p, itemStyle: { color: cssv(TYPE_COLOR[types[p[2]]]) } })), symbol: 'rect', symbolSize: [Math.max(2, Math.min(8, 900 / Math.max(10, xmax))), 8], large: pts.length > 20000 }],
    }), { group: 'lab' }));

    // memory and size
    const mEl = h('div', { class: 'chart short' });
    const sEl = h('div', { class: 'chart short' });
    parts.push(h('div', { class: 'grid two' },
      card('Synaptic memory', 'Sum of short-term traces and sum of weights over every eligible synapse. Weights only rise above their 0.5 start through consolidation, which needs a neuromodulatory signal at the target.', legend([{ label: 'Trace sum', color: 'var(--series-1)' }, { label: 'Weight sum', color: 'var(--series-2)' }]), mEl),
      card('Network size', 'Neurons and edges alive at each tick. Under fixed wiring these stay constant.', legend([{ label: 'Neurons', color: 'var(--series-1)' }, { label: 'Edges', color: 'var(--series-2)' }]), sEl)));
    setTimeout(() => {
      chart(mEl, (t) => ({ ...base(t, { grid: { left: 52, right: 20, top: 10, bottom: 28 } }), xAxis: xa(t), yAxis: yValue(t, { min: 0 }), dataZoom: [{ type: 'inside', filterMode: 'none' }],
        tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Tick ${ps[0].value[0]}`, ps.map((q, k) => ({ color: t.series[k], label: q.seriesName, value: q.value[1].toFixed(3) }))) },
        series: [line('Trace sum', a.rows.map((r) => [r[ca.tick], r[ca.trace_sum]]), t.series[0]), line('Weight sum', a.rows.map((r) => [r[ca.tick], r[ca.weight_sum]]), t.series[1])] }), { group: 'lab' });
      chart(sEl, (t) => ({ ...base(t, { grid: { left: 52, right: 20, top: 10, bottom: 28 } }), xAxis: xa(t), yAxis: yValue(t, { min: 0 }), dataZoom: [{ type: 'inside', filterMode: 'none' }],
        tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Tick ${ps[0].value[0]}`, ps.map((q, k) => ({ color: t.series[k], label: q.seriesName, value: q.value[1] }))) },
        series: [line('Neurons', a.rows.map((r) => [r[ca.tick], r[ca.neurons]]), t.series[0], { step: 'end' }), line('Edges', a.rows.map((r) => [r[ca.tick], r[ca.edges]]), t.series[1], { step: 'end' })] }), { group: 'lab' });
    });

    const edits = [];
    for (const r of a.rows) for (const [kind, ends] of r[ca.edits]) edits.push({ tick: r[ca.tick], kind: kind.replace('_', ' '), ends: ends.join(' → ') });
    if (edits.length) parts.push(card(`Structural edits during life · ${a.id}`, `${edits.length} edits. Endpoints are neuron IDs; “new” neurons were grown during this lifetime.`, dataTable([{ key: 'tick', label: 'Tick', num: true }, { key: 'kind', label: 'Edit' }, { key: 'ends', label: 'Endpoints' }], edits, { sortable: false, maxHeight: '300px' })));
    parts.push(h('p', { class: 'foot' }, h('a', { href: link('circuits', { arm: a.arm, id: a.id }) }, `Open ${a.id} in the circuit viewer →`)));
  }
  return parts;
}

function qCard(r, xa) {
  const ci = Object.fromEntries(r.columns.map((c, i) => [c, i]));
  const el = h('div', { class: 'chart' });
  const labels = r.q_labels;
  const n = r.rows[0]?.[ci.q].length || 6;
  const c = card(`What the regression predicts · ${r.id}`,
    'Each line is one linear model’s predicted discounted return for an action, given this tick’s active features. The controller takes the highest; dots mark the action it chose. Wait is “button −1” in the panel chart.',
    legend(labels.slice(0, n).map((l, i) => ({ label: l, color: `var(--series-${i + 1})` }))), el);
  setTimeout(() => chart(el, (t) => ({
    ...base(t, { grid: { left: 52, right: 24, top: 14, bottom: 30 } }), xAxis: xa(t), yAxis: yValue(t, { scale: true, name: 'predicted return' }),
    dataZoom: [{ type: 'inside', filterMode: 'none' }],
    tooltip: { ...base(t).tooltip, formatter: (ps) => {
      const row = r.rows[ps[0].dataIndex];
      const chosen = row[ci.button] + 1;
      return tt(`Tick ${row[ci.tick]} · chose ${labels[chosen]}`, row[ci.q].map((v, i) => ({ color: t.series[i], label: labels[i] + (i === chosen ? ' ←' : ''), value: v.toFixed(2) })));
    } },
    series: [
      ...labels.slice(0, n).map((l, i) => line(l, r.rows.map((row) => [row[ci.tick], row[ci.q][i] ?? null]), t.series[i], { lineStyle: { width: 1.5, color: t.series[i] } })),
      { type: 'scatter', name: 'chosen', symbolSize: 7, data: r.rows.map((row) => ({ value: [row[ci.tick], row[ci.q][row[ci.button] + 1]], itemStyle: { color: t.series[row[ci.button] + 1], borderColor: t.surface1, borderWidth: 2 } })), z: 5 },
    ],
  }), { group: 'lab' }));
  return c;
}
