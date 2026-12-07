import {
  ARMS, DEATHS, api, armColor, axisNum, base, card, chart, dataTable, fmt, h, legend, line, link, median, pageHead,
  stat, badge, tableToggle, tt, xValue, yValue, zoom, errorBox, downloadCSV,
} from './core.js';

const DEVICE_LABEL = { power: 'Master power on', heating: 'Heater actually heating', cooling: 'AC actually cooling', vent: 'Vent open', light: 'Light on' };

export async function render(root, alive) {
  const [summary, meta] = await Promise.all([api.get('/api/summary'), api.get('/api/life-meta')]);
  const rec = summary.champion_record;
  const champ = summary.champion;
  root.append(pageHead('Endurance: the stage 4 room',
    'After passing stage 3, the fixed-wiring run was resumed in stage 4. Every controller lives in one shared stage 3 style room (the panel remaps at tick 48) with no tick limit, and selection ranks them by ticks alive. The run was stopped by hand while the record holder was still alive.'));

  const early = await api.get('/api/life?from=0&to=400');
  const minH = Math.min(...early.health);
  const minAt = early.tick[early.health.indexOf(minH)];
  const powerOn = early.tick[early.devices.findIndex((d) => (d & 8) && (d & 2))];
  root.append(h('div', { class: 'stats' },
    stat('Ticks alive when stopped', fmt.int(rec.ticks_alive), `${champ.id} · generation ${fmt.int(rec.generation)}`, 'hero'),
    stat('Simulated time', `${(rec.ticks_alive / 86400).toFixed(2)} days`, 'one tick is one simulated second'),
    stat('Explorer replay', meta.alive_at_record ? 'Alive at record' : 'Did not reproduce',
      `replayed the saved blueprint in its room; still alive at ${fmt.int(meta.ticks)} ticks${meta.death ? '' : ' (no death)'}`),
    stat('Closest call', fmt.pct(minH, 1) + ' health', `at tick ${minAt}; master power with heater first on at tick ${powerOn}`),
  ));

  // ── 1,120 deaths, then one survivor ────────────────────────────────
  const endurance = await api.get('/api/endurance').catch((e) => e);
  const deathsEl = h('div', { class: 'chart' });
  root.append(card('1,120 controllers died at tick 51–52; the next mutant survived',
    'Ticks alive for every controller in each stage 4 generation (log scale). All 56 completed generations (8,777–8,832) share the same room. Their 1,120 controllers each died of cumulative injury at tick 51 or 52. Generation 8,833 never finished, because its controller 018 was still alive when the run was stopped. Only that record holder is known for generation 8,833.',
    deathsEl));

  // ── the first ticks ────────────────────────────────────────────────
  const firstTemp = h('div', { class: 'chart' });
  const firstHealth = h('div', { class: 'chart short' });
  const firstDev = h('div', { class: 'chart short' });
  const firstNote = h('p', { class: 'foot' }, 'Simulating the parent live…');
  root.append(card('The first 50 ticks decided it',
    `The record room starts at 20.9 °C in a cold ambient, with master power off and the vent closed. Here is the champion next to its parent ${champ.parent}, simulated live in the same room. Both press buttons early, but the heater only heats once master power is on as well. The champion closed that circuit at tick ${powerOn} with ${fmt.pct(early.health[powerOn - 1], 1)} health left.`,
    legend([{ label: `${champ.id} (champion)`, color: armColor('fixed') }, { label: `${champ.parent} (parent)`, color: 'var(--neutral-strong)' }, { label: 'Comfort band 23–25 °C', color: 'var(--band-comfort)', kind: 'band' }]),
    firstTemp, h('h3', {}, 'Health'), firstHealth, h('h3', {}, 'Heating actually on (master power and heater)'), firstDev, firstNote));

  // ── whole life ─────────────────────────────────────────────────────
  const lifeTemp = h('div', { class: 'chart tall' });
  const lifeDuty = h('div', { class: 'chart short' });
  const lifePress = h('div', { class: 'chart short' });
  const lifeInfo = h('p', { class: 'foot' });
  root.append(card(`Its whole life: ${fmt.int(meta.ticks)} ticks`,
    `The explorer replayed the champion’s saved blueprint in its own room, through the recorded ${fmt.int(rec.ticks_alive)} ticks and on to ${fmt.int(meta.ticks)}. Zoom in to load finer bins; below 1,500 ticks it shows every tick. After recovering from the opening, it settles into a steady cycle. The heater stays switched on, the AC is never used, and master power is toggled to regulate.`,
    legend([{ label: 'Mean temperature per bin', color: armColor('fixed') }, { label: 'Min–max range per bin', color: 'var(--seq-1)', kind: 'band' }, { label: 'Comfort band 23–25 °C', color: 'var(--band-comfort)', kind: 'band' }]),
    lifeTemp, h('h3', {}, 'Device duty cycle per bin'), legend(['power', 'heating'].map((k, i) => ({ label: DEVICE_LABEL[k], color: `var(--series-${i + 1})` }))), lifeDuty,
    h('h3', {}, 'Button presses per bin'), lifePress, lifeInfo));

  // ── generalization ─────────────────────────────────────────────────
  const genBox = h('div');
  root.append(card(`Is it a specialist? ${endurance instanceof Error ? '' : endurance.rooms.seed.length} fresh stage 4 rooms`,
    `Every saved controller and the three baselines, run in fresh stage 4 rooms that nobody trained on (seeds derived from "explorer-endurance"), capped at ${endurance instanceof Error ? '5,000' : fmt.int(endurance.cap)} ticks. The record room is shown separately. Stage 4 counts a controller as surviving once it reaches 100 ticks.`, genBox));

  // draw everything
  if (endurance instanceof Error) {
    deathsEl.replaceWith(errorBox('Stage 4 sweep still building: ' + endurance.message));
    genBox.append(errorBox('Still building: ' + endurance.message));
  } else {
    drawDeaths(deathsEl, endurance, rec);
    drawGeneralization(genBox, endurance);
  }
  drawFirst(firstTemp, firstHealth, firstDev, firstNote, early, rec, champ);
  drawLife(lifeTemp, lifeDuty, lifePress, lifeInfo, meta, rec);
}

function drawDeaths(el, e, rec) {
  const rows = e.stage4_trials.rows;
  const pts = rows.map((r, i) => [r[0] + ((i % 20) - 9.5) * 0.035, r[1], r[2]]);
  chart(el, (t) => ({
    ...base(t, { grid: { left: 64, right: 24, top: 18, bottom: 40 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => q.seriesId === 'champ'
      ? tt('Generation 8,833 · record holder', [{ label: 'Ticks alive at stop', value: fmt.int(rec.ticks_alive) }, { label: 'Controller', value: rec.id }])
      : tt(`Generation ${Math.round(q.value[0])}`, [{ label: 'Ticks alive', value: q.value[1] }, { label: 'Death', value: DEATHS[q.value[2]] }]) },
    xAxis: xValue(t, { name: 'Generation', min: 8776, max: 8834, axisLabel: { color: t.text2, formatter: (v) => Math.round(v).toLocaleString('en-US') } }),
    yAxis: yValue(t, { type: 'log', min: 10, max: 1e6, name: 'Ticks alive (log)', logBase: 10 }),
    series: [
      { type: 'scatter', id: 'all', data: pts, symbolSize: 7, itemStyle: { color: t.neutralMark, opacity: 0.6 } },
      { type: 'scatter', id: 'champ', data: [[8833, rec.ticks_alive]], symbolSize: 12, itemStyle: { color: t.series[0], borderColor: t.surface1, borderWidth: 2 },
        label: { show: true, position: 'left', color: t.text1, formatter: `${rec.id}: ${fmt.int(rec.ticks_alive)} ticks, alive at stop`, fontSize: 12 } },
    ],
  }));
}

async function drawFirst(tEl, hEl, dEl, note, early, rec, champ) {
  let parent = null;
  try {
    parent = await api.post('/api/simulate', { arm: 'fixed', id: champ.parent, stage: 4, mode: 'remap', seed: rec.seed, max_ticks: 400 });
    const pc = Object.fromEntries(parent.columns.map((c, i) => [c, i]));
    const split = parent.rows.findIndex((r, i) => Math.abs(r[pc.temperature] - early.temperature[i]) > 0.002 || r[pc.button] !== early.button[i]);
    note.textContent = `The two lines overlap exactly until tick ${split >= 0 ? parent.rows[split][pc.tick] : parent.ticks}, where the champion's first different press happens. Parent ${champ.parent}: ${parent.death ? `died at tick ${parent.ticks} (${parent.death.replace('_', ' ')})` : `alive at ${parent.ticks}`}. Simulated live in ${parent.seconds}s with the project’s simulator. Open either in the room lab for the spike raster: `;
    note.append(h('a', { href: link('lab', { arm: 'fixed', id: champ.id, stage: 4, mode: 'remap', seed: rec.seed, max: 300 }) }, 'champion'), ' · ',
      h('a', { href: link('lab', { arm: 'fixed', id: champ.parent, stage: 4, mode: 'remap', seed: rec.seed, max: 300 }) }, 'parent'), '.');
  } catch (err) { note.textContent = 'Parent simulation failed: ' + err.message; }
  const N = 160;
  const champT = early.tick.slice(0, N).map((x, i) => [x, early.temperature[i]]);
  const champH = early.tick.slice(0, N).map((x, i) => [x, early.health[i]]);
  const champD = early.tick.slice(0, N).map((x, i) => [x, (early.devices[i] & 10) === 10 ? 1 : 0]);
  const pr = parent ? parent.rows : [];
  const ci = parent ? Object.fromEntries(parent.columns.map((c, i) => [c, i])) : {};
  const parT = pr.slice(0, N).map((r) => [r[ci.tick], r[ci.temperature]]);
  const parH = pr.slice(0, N).map((r) => [r[ci.tick], r[ci.health]]);
  const parD = pr.slice(0, N).map((r) => [r[ci.tick], (r[ci.devices] & 10) === 10 ? 1 : 0]);
  const neutral = () => getComputedStyle(document.documentElement).getPropertyValue('--neutral-strong').trim();
  const common = (t) => ({ ...base(t, { grid: { left: 52, right: 24, top: 14, bottom: 30 } }), xAxis: xValue(t, { min: 1, max: N }) });
  const fmtTip = (unit, f) => (ps) => tt(`Tick ${ps[0].value[0]}`, ps.map((q) => ({ color: q.seriesId === 'c' ? armColor('fixed') : neutral(), label: q.seriesId === 'c' ? 'Champion' : 'Parent', value: f(q.value[1]) + unit })));
  chart(tEl, (t) => ({
    ...common(t), yAxis: yValue(t, { min: 10, max: 30, name: '°C' }),
    tooltip: { ...base(t).tooltip, formatter: fmtTip(' °C', (v) => v.toFixed(2)) },
    series: [
      line('Champion', champT, armColor('fixed'), { id: 'c', markArea: { silent: true, itemStyle: { color: t.bandComfort }, data: [[{ yAxis: 23 }, { yAxis: 25 }]] },
        markLine: { symbol: 'none', silent: true, lineStyle: { color: t.axis, width: 1 }, label: { color: t.text2, fontSize: 11, formatter: '{b}' }, data: [{ xAxis: 48, name: 'panel remaps' }] } }),
      line('Parent', parT, neutral(), { id: 'p' }),
    ],
  }), { group: 'first' });
  chart(hEl, (t) => ({
    ...common(t), yAxis: yValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
    tooltip: { ...base(t).tooltip, formatter: fmtTip('', (v) => fmt.pct(v, 1)) },
    series: [line('Champion', champH, armColor('fixed'), { id: 'c' }), line('Parent', parH, neutral(), { id: 'p' })],
  }), { group: 'first' });
  chart(dEl, (t) => ({
    ...common(t), yAxis: yValue(t, { min: 0, max: 1, interval: 1, axisLabel: { color: t.text2, formatter: (v) => (v ? 'on' : 'off') } }),
    tooltip: { ...base(t).tooltip, formatter: fmtTip('', (v) => (v ? 'heating' : 'off')) },
    series: [line('Champion', champD, armColor('fixed'), { id: 'c', step: 'end' }), line('Parent', parD, neutral(), { id: 'p', step: 'end', lineStyle: { width: 2, color: neutral(), opacity: 0.8 } })],
  }), { group: 'first' });
}

function drawLife(tEl, dEl, pEl, info, meta, rec) {
  let current = null;
  let pending = 0;
  const tChart = chart(tEl, () => ({}), { group: 'life' });
  const dChart = chart(dEl, () => ({}), { group: 'life' });
  const pChart = chart(pEl, () => ({}), { group: 'life' });
  let range = [0, meta.ticks];

  async function load(a, b) {
    const mine = ++pending;
    tEl.style.opacity = 0.6;
    const d = await api.fresh(`/api/life?from=${Math.floor(a)}&to=${Math.ceil(b)}&bins=1500`);
    if (mine !== pending) return;
    tEl.style.opacity = 1;
    current = d;
    paint();
  }

  function paint() {
    const d = current;
    const zoomOpt = (t) => [
      { type: 'inside', filterMode: 'none', startValue: range[0], endValue: range[1] },
      { ...zoom(t)[1], startValue: range[0], endValue: range[1] },
    ];
    const recordLine = (t) => ({ symbol: 'none', silent: true, lineStyle: { color: t.series[3], type: [6, 4], width: 1.5 }, label: { color: t.text2, fontSize: 11, formatter: 'run stopped (record)', position: 'insideEndTop' }, data: [{ xAxis: rec.ticks_alive }] });
    const xa = (t) => xValue(t, { min: 1, max: meta.ticks });
    if (d.raw) {
      info.textContent = `Showing every tick ${fmt.int(d.start + 1)}–${fmt.int(d.stop)}.`;
      const temp = d.tick.map((x, i) => [x, d.temperature[i]]);
      tChart.render((t) => ({
        ...base(t, { grid: { left: 52, right: 24, top: 16, bottom: 70 } }), xAxis: xa(t), yAxis: yValue(t, { scale: true, name: '°C' }), dataZoom: zoomOpt(t),
        tooltip: { ...base(t).tooltip, formatter: (ps) => { const i = ps[0].dataIndex; return tt(`Tick ${d.tick[i].toLocaleString('en-US')}`, [{ color: armColor('fixed'), label: 'Temperature', value: d.temperature[i].toFixed(2) + ' °C' }, { label: 'Health', value: fmt.pct(d.health[i], 1) }, { label: 'Button', value: d.button[i] < 0 ? '—' : d.button[i] }, { label: 'Power / heater', value: `${d.devices[i] & 8 ? 'on' : 'off'} / ${d.devices[i] & 2 ? 'on' : 'off'}` }]); } },
        series: [line('Temperature', temp, armColor('fixed'), { markArea: { silent: true, itemStyle: { color: t.bandComfort }, data: [[{ yAxis: 23 }, { yAxis: 25 }]] }, markLine: recordLine(t) })],
      }));
      dChart.render((t) => ({
        ...base(t, { grid: { left: 52, right: 24, top: 10, bottom: 24 } }), xAxis: xa(t), yAxis: yValue(t, { min: 0, max: 1, interval: 1, axisLabel: { color: t.text2, formatter: (v) => (v ? 'on' : 'off') } }), dataZoom: [{ type: 'inside', filterMode: 'none', startValue: range[0], endValue: range[1] }],
        series: [line('Power', d.tick.map((x, i) => [x, d.devices[i] & 8 ? 1 : 0]), t.series[0], { step: 'end' }), line('Heating', d.tick.map((x, i) => [x, (d.devices[i] & 10) === 10 ? 0.96 : 0.04]), t.series[1], { step: 'end' })],
        tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Tick ${ps[0].value[0].toLocaleString('en-US')}`, ps.map((q, k) => ({ color: t.series[k], label: q.seriesName, value: q.value[1] > 0.5 ? 'on' : 'off' }))) },
      }));
      pChart.render((t) => ({
        ...base(t, { grid: { left: 52, right: 24, top: 10, bottom: 24 } }), xAxis: xa(t), yAxis: yValue(t, { min: -0.5, max: 4.5, interval: 1, name: 'button' }), dataZoom: [{ type: 'inside', filterMode: 'none', startValue: range[0], endValue: range[1] }],
        tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(`Tick ${q.value[0].toLocaleString('en-US')}`, [{ label: 'Pressed button', value: q.value[1] }]) },
        series: [{ type: 'scatter', data: d.tick.map((x, i) => d.button[i] >= 0 ? [x, d.button[i]] : null).filter(Boolean), symbolSize: 8, itemStyle: { color: t.neutralStrong } }],
      }));
    } else {
      info.textContent = `Showing ${d.t0.length.toLocaleString('en-US')} bins of about ${fmt.int(d.width)} ticks (${fmt.int(d.start + 1)}–${fmt.int(d.stop)}). Long-run comfort in this window: ${fmt.pct(d.comfort.reduce((a, b) => a + b, 0) / d.comfort.length)}; lowest health ${fmt.pct(Math.min(...d.hmin), 1)}.`;
      const mid = (i) => (d.t0[i] + d.t1[i]) / 2;
      tChart.render((t) => ({
        ...base(t, { grid: { left: 52, right: 24, top: 16, bottom: 70 } }), xAxis: xa(t), yAxis: yValue(t, { scale: true, name: '°C' }), dataZoom: zoomOpt(t),
        tooltip: { ...base(t).tooltip, formatter: (ps) => { const i = ps[0].dataIndex; return tt(`Ticks ${d.t0[i].toLocaleString('en-US')}–${d.t1[i].toLocaleString('en-US')}`, [{ color: armColor('fixed'), label: 'Mean', value: d.tmean[i].toFixed(2) + ' °C' }, { label: 'Range', value: `${d.tmin[i].toFixed(1)}–${d.tmax[i].toFixed(1)} °C` }, { label: 'In comfort', value: fmt.pct(d.comfort[i]) }, { label: 'Lowest health', value: fmt.pct(d.hmin[i], 1) }]); } },
        series: [
          { type: 'custom', silent: true, data: d.t0.map((_, i) => [mid(i), d.tmin[i], d.tmax[i]]), encode: { x: 0, y: [1, 2] }, z: 1,
            renderItem: (pp, api) => {
              const i = pp.dataIndex;
              if (i >= d.t0.length - 1) return null;
              const a0 = api.coord([mid(i), d.tmin[i]]), a1 = api.coord([mid(i), d.tmax[i]]);
              const b0 = api.coord([mid(i + 1), d.tmin[i + 1]]), b1 = api.coord([mid(i + 1), d.tmax[i + 1]]);
              return { type: 'polygon', shape: { points: [a0, b0, b1, a1] }, style: { fill: t.seq[1], opacity: t.dark ? 0.7 : 0.85 } };
            } },
          line('Mean', d.t0.map((_, i) => [mid(i), d.tmean[i]]), armColor('fixed'), { markArea: { silent: true, itemStyle: { color: t.bandComfort }, data: [[{ yAxis: 23 }, { yAxis: 25 }]] }, markLine: recordLine(t) }),
        ],
      }));
      dChart.render((t) => ({
        ...base(t, { grid: { left: 52, right: 24, top: 10, bottom: 24 } }), xAxis: xa(t), yAxis: yValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }), dataZoom: [{ type: 'inside', filterMode: 'none', startValue: range[0], endValue: range[1] }],
        tooltip: { ...base(t).tooltip, formatter: (ps) => { const i = ps[0].dataIndex; return tt(`Ticks ${d.t0[i].toLocaleString('en-US')}–${d.t1[i].toLocaleString('en-US')}`, [['power', 0], ['heating', 1], ['cooling', null], ['vent', null], ['light', null]].map(([k, s]) => ({ color: s == null ? null : t.series[s], label: DEVICE_LABEL[k], value: fmt.pct(d[k][i]) }))); } },
        series: [line('Power', d.t0.map((_, i) => [mid(i), d.power[i]]), t.series[0]), line('Heating', d.t0.map((_, i) => [mid(i), d.heating[i]]), t.series[1])],
      }));
      pChart.render((t) => ({
        ...base(t, { grid: { left: 52, right: 24, top: 10, bottom: 24 } }), xAxis: xa(t), yAxis: yValue(t, { min: 0 }), dataZoom: [{ type: 'inside', filterMode: 'none', startValue: range[0], endValue: range[1] }],
        tooltip: { ...base(t).tooltip, formatter: (ps) => { const i = ps[0].dataIndex; return tt(`Ticks ${d.t0[i].toLocaleString('en-US')}–${d.t1[i].toLocaleString('en-US')}`, [{ color: t.neutralStrong, label: 'Presses', value: d.presses[i].toLocaleString('en-US') }, { label: 'Per 100 ticks', value: (100 * d.presses[i] / (d.t1[i] - d.t0[i] + 1)).toFixed(1) }]); } },
        series: [line('Presses', d.t0.map((_, i) => [mid(i), d.presses[i]]), t.neutralStrong)],
      }));
    }
  }

  let timer = null;
  tChart.inst.on('datazoom', () => {
    const opt = tChart.inst.getOption();
    const dz = opt.dataZoom[0];
    const a = dz.startValue ?? (dz.start / 100) * meta.ticks;
    const b = dz.endValue ?? (dz.end / 100) * meta.ticks;
    range = [Math.max(0, a), Math.min(meta.ticks, b)];
    clearTimeout(timer);
    timer = setTimeout(() => load(range[0], range[1]), 180);
  });
  load(0, meta.ticks);
}

function drawGeneralization(box, e) {
  const cols = Object.fromEntries(e.columns.map((c, i) => [c, i]));
  const order = ['baseline/reference', 'baseline/random', 'baseline/idle', ...Object.keys(e.controllers).filter((k) => !k.startsWith('baseline/'))];
  const rows = order.map((key) => {
    const c = e.controllers[key];
    const alive = c.rooms[cols.ticks_alive];
    const n = alive.length;
    return {
      key, label: c.kind === 'baseline' ? c.label : `${key} · ${c.kind === 'endurance' ? 'champion' : c.kind === 'stage3-pass' ? 'stage 3 pass' : c.arm === 'plastic' ? 'rewiring' : 'fixed'}`, arm: c.arm, kind: c.kind,
      median: median(alive), survived100: alive.filter((v) => v >= 100).length / n,
      cap: c.rooms[cols.alive_at_cap].filter(Boolean).length / n,
      comfort: c.rooms[cols.comfort].reduce((a, b) => a + b, 0) / n,
      record: c.record_room[cols.ticks_alive], recordAlive: c.record_room[cols.alive_at_cap],
      alive,
    };
  });
  const el = h('div', { class: 'chart tall' });
  box.append(legend([{ label: 'Fixed-wiring controller', color: armColor('fixed'), kind: 'dot' }, { label: 'Rewiring controller', color: armColor('plastic'), kind: 'dot' }, { label: 'Baseline', color: 'var(--neutral-mark)', kind: 'dot' }, { label: 'Record room', color: 'var(--text-1)', kind: 'dot' }]));
  box.append(el);
  const colorOf = (r, t) => (r.kind === 'baseline' ? t.neutralMark : r.arm === 'fixed' ? t.series[0] : r.arm === 'plastic' ? t.series[1] : t.neutralMark);
  chart(el, (t) => ({
    ...base(t, { grid: { left: 210, right: 30, top: 14, bottom: 40 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => {
      const r = rows[Math.round(q.value[1])];
      if (q.seriesId === 'rec') return tt(`${r.label} · record room`, [{ label: 'Ticks alive', value: r.recordAlive ? `≥ ${fmt.int(e.cap)} (cap)` : fmt.int(r.record) }]);
      return tt(`${r.label}`, [{ label: 'Ticks alive in this room', value: q.value[0] >= e.cap ? `≥ ${fmt.int(e.cap)} (cap)` : fmt.int(q.value[0]) }, { label: 'Median over rooms', value: fmt.int(r.median) }, { label: 'Reached 100 ticks', value: fmt.pct(r.survived100) }]);
    } },
    xAxis: xValue(t, { type: 'log', min: 1, max: e.cap * 1.3, name: 'Ticks alive (log, capped at ' + e.cap.toLocaleString('en-US') + ')', axisLabel: { color: t.text2, formatter: axisNum } }),
    yAxis: { type: 'value', min: -1, max: rows.length, inverse: true, interval: 1, splitLine: { show: false }, axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: t.text2, formatter: (v) => (rows[v] ? rows[v].label : '') } },
    series: [
      { type: 'scatter', id: 'pts', symbolSize: 6, data: rows.flatMap((r, i) => r.alive.map((v, j) => ({ value: [Math.max(1, v), i + (((j * 37) % 100) / 100 - 0.5) * 0.55], itemStyle: { color: colorOf(r, t), opacity: 0.55 } }))) },
      { type: 'scatter', id: 'rec', symbol: 'diamond', symbolSize: 12, data: rows.map((r, i) => ({ value: [Math.max(1, r.recordAlive ? e.cap : r.record), i], itemStyle: { color: t.text1, borderColor: t.surface1, borderWidth: 2 } })) },
      { type: 'line', silent: true, data: [], markLine: { symbol: 'none', silent: true, lineStyle: { color: t.series[3], type: [6, 4], width: 1.5 }, label: { color: t.text2, fontSize: 11, formatter: '100-tick target' }, data: [{ xAxis: 100 }] } },
    ],
  }));
  const columns = [
    { key: 'label', label: 'Controller' },
    { key: 'median', label: 'Median ticks alive', num: true, fmt: fmt.int },
    { key: 'survived100', label: 'Reached 100 ticks', num: true, fmt: (v) => fmt.pct(v) },
    { key: 'cap', label: `Alive at ${e.cap.toLocaleString('en-US')}`, num: true, fmt: (v) => fmt.pct(v) },
    { key: 'comfort', label: 'Comfort (lived ticks)', num: true, fmt: (v) => fmt.pct(v) },
    { key: 'record', label: 'Record room', num: true, render: (r) => (r.recordAlive ? `≥ ${fmt.int(e.cap)}` : fmt.int(r.record)) },
  ];
  box.append(h('div', { class: 'row', style: { margin: '10px 0 6px' } }, h('strong', {}, 'Summary'), h('span', { class: 'spacer' }),
    h('button', { class: 'small', onclick: () => downloadCSV('temper-v3-stage4-sweep.csv', [{ key: 'controller' }, { key: 'room' }, { key: 'seed' }, { key: 'ticks_alive' }, { key: 'death' }, { key: 'comfort' }], rows.flatMap((r) => r.alive.map((v, j) => ({ controller: r.key, room: j, seed: e.rooms.seed[j], ticks_alive: v, death: DEATHS[e.controllers[r.key].rooms[cols.death][j]], comfort: e.controllers[r.key].rooms[cols.comfort][j] })))) }, 'Download per-room CSV')));
  box.append(dataTable(columns, rows, { sortable: true }));

  // What separates the rooms the champion survives?
  const champKey = Object.keys(e.controllers).find((k) => e.controllers[k].kind === 'endurance');
  if (champKey) {
    const alive = e.controllers[champKey].rooms[cols.ticks_alive];
    const feats = [['warm', (v) => (v > 0 ? 'warm room' : 'cold room')], ['power0', (v) => (v ? 'power starts on' : 'power starts off')], ['vent0', (v) => (v ? 'vent starts open' : 'vent starts closed')], ['delay', (v) => `${v}-tick control delay`]];
    const tbl = [];
    for (const [f, label] of feats) {
      const groups = {};
      e.rooms[f].forEach((v, j) => { (groups[label(v)] ||= []).push(alive[j]); });
      for (const [g, vals] of Object.entries(groups)) tbl.push({ feature: g, n: vals.length, reach: vals.filter((v) => v >= 100).length / vals.length, cap: vals.filter((v) => v >= e.cap).length / vals.length, median: median(vals) });
    }
    box.append(h('h3', {}, `${champKey} by room condition (fresh rooms)`));
    box.append(dataTable([{ key: 'feature', label: 'Room condition' }, { key: 'n', label: 'Rooms', num: true }, { key: 'reach', label: 'Reached 100 ticks', num: true, fmt: (v) => fmt.pct(v) }, { key: 'cap', label: `Alive at ${e.cap.toLocaleString('en-US')}`, num: true, fmt: (v) => fmt.pct(v) }, { key: 'median', label: 'Median ticks alive', num: true, fmt: fmt.int }], tbl, { sortable: false }));
    const rr = e.record_room;
    box.append(h('p', { class: 'foot' }, `Record room: ${rr.warm > 0 ? 'warm' : 'cold'}, starts at ${rr.temp0.toFixed(1)} °C, base ambient ${rr.ambient0.toFixed(1)} °C, ${rr.delay}-tick delay, power ${rr.power0 ? 'on' : 'off'}, vent ${rr.vent0 ? 'open' : 'closed'}.`));
  }
}
