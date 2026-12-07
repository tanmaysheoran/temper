import {
  ARMS, SENSES, api, armColor, base, card, chart, downloadCSV, field, fmt, h, legend, line, pageHead, params, seg,
  select, setParams, smooth, tableToggle, dataTable, tt, xValue, yValue, zoom, xCategory, mean,
} from './core.js';

const pct = (v) => fmt.pct(v);
const n2 = (v) => fmt.num(v, 2);
const n3 = (v) => fmt.num(v, 3);
const n1 = (v) => fmt.num(v, 1);
const int = (v) => fmt.int(v);

export const METRICS = [
  { group: 'Training score', key: 'survival', label: 'Survival', elite: 'e_survival', pop: 'p_survival', max: 'p_survival_max', fmt: pct, min: 0, maxv: 1, threshold: 0.8, tlabel: 'promotion 80%' },
  { group: 'Training score', key: 'comfort', label: 'Time in comfort', elite: 'e_comfort', pop: 'p_comfort', max: 'p_comfort_max', fmt: pct, min: 0, threshold: 0.35, tlabel: 'promotion 35%' },
  { group: 'Training score', key: 'excursion', label: 'Mean excursion (°C)', elite: 'e_excursion', pop: 'p_excursion', fmt: n2, min: 0 },
  { group: 'Training score', key: 'ticks', label: 'Mean ticks lived (of 96)', elite: 'e_ticks', pop: 'p_ticks', fmt: n1, min: 0 },
  { group: 'Training score', key: 'full', label: 'Share of population surviving every room', pop: 'p_full', fmt: pct, min: 0 },
  { group: 'Training score', key: 'neural', label: 'Neural cost (surviving trials)', elite: 'e_neural', pop: 'p_neural', fmt: int, min: 0 },
  { group: 'Training score', key: 'energy', label: 'Device energy (surviving trials)', elite: 'e_energy', pop: 'p_energy', fmt: n1, min: 0 },
  { group: 'Selection', key: 'pareto', label: 'First Pareto front size', elite: 'pareto', fmt: int, min: 0 },
  { group: 'Selection', key: 'transfers', label: 'Rule transfers per generation', elite: 'transfers', fmt: int, min: 0 },
  { group: 'Selection', key: 'seconds', label: 'Seconds per generation', elite: 'seconds', fmt: n2, min: 0 },
  { group: 'Circuit (recovered)', key: 'threshold', label: 'Firing threshold', topo: true, elite: 'e_threshold', pop: 'p_threshold', max: 'p_threshold_max', fmt: n3, min: 0, threshold: 0.5, tlabel: 'one synapse (0.5)' },
  { group: 'Circuit (recovered)', key: 'below', label: 'Share with threshold below 0.5', topo: true, pop: 'p_below_half', fmt: pct, min: 0, maxv: 1 },
  { group: 'Circuit (recovered)', key: 'nodes', label: 'Hidden neurons', topo: true, elite: 'e_nodes', pop: 'p_nodes', fmt: n1, min: 0 },
  { group: 'Circuit (recovered)', key: 'assoc', label: 'Association neurons', topo: true, elite: 'e_assoc', pop: 'p_assoc', fmt: n1, min: 0 },
  { group: 'Circuit (recovered)', key: 'inhib', label: 'Inhibitory interneurons', topo: true, elite: 'e_inhib', pop: 'p_inhib', fmt: n1, min: 0 },
  { group: 'Circuit (recovered)', key: 'disinhib', label: 'Disinhibitory interneurons', topo: true, elite: 'e_disinhib', pop: 'p_disinhib', fmt: n1, min: 0 },
  { group: 'Circuit (recovered)', key: 'gate', label: 'Neuromodulatory neurons', topo: true, elite: 'e_gate', pop: 'p_gate', fmt: n1, min: 0 },
  { group: 'Circuit (recovered)', key: 'edges', label: 'Inherited edges', topo: true, elite: 'e_edges', pop: 'p_edges', fmt: n1, min: 0 },
  { group: 'Circuit (recovered)', key: 'cooldown', label: 'Motor cooldown (ticks)', topo: true, elite: 'e_cooldown', pop: 'p_cooldown', fmt: n2, min: 0 },
  { group: 'Rewiring rule (population mean)', key: 'interval', label: 'Rule: edit interval (ticks)', pop: 'r_interval', fmt: n2 },
  { group: 'Rewiring rule (population mean)', key: 'distress_bias', label: 'Rule: distress bias', pop: 'r_distress_bias', fmt: n3 },
  { group: 'Rewiring rule (population mean)', key: 'growth', label: 'Rule: growth probability', pop: 'r_growth', fmt: n3 },
  { group: 'Rewiring rule (population mean)', key: 'neuron_chance', label: 'Rule: neuron add/retire chance', pop: 'r_neuron_chance', fmt: n3 },
  { group: 'Rewiring rule (population mean)', key: 'weak_trace', label: 'Rule: weak-trace prune cutoff', pop: 'r_weak_trace', fmt: n3 },
  { group: 'Live edits after rule exchange (population total)', key: 'pe_grow_edge', label: 'Edits: grown edges', pop: 'pe_grow_edge', fmt: int, min: 0 },
  { group: 'Live edits after rule exchange (population total)', key: 'pe_grow_neuron', label: 'Edits: grown neurons', pop: 'pe_grow_neuron', fmt: int, min: 0 },
  { group: 'Live edits after rule exchange (population total)', key: 'pe_prune_edge', label: 'Edits: pruned edges', pop: 'pe_prune_edge', fmt: int, min: 0 },
  { group: 'Live edits after rule exchange (population total)', key: 'pe_retire_neuron', label: 'Edits: retired neurons', pop: 'pe_retire_neuron', fmt: int, min: 0 },
];
const VIEWS = [['elite', 'Generation elite'], ['pop', 'Population mean'], ['max', 'Population best']];
const STAGE_FILL = ['--seq-3', '--seq-4', '--seq-5', '--seq-7'];

export async function loadSeries() {
  const [gens, topo] = await Promise.all([api.get('/api/generations'), api.get('/api/topology')]);
  return { gens, topo };
}

function hoursAxis(gens) {
  const out = {};
  for (const arm of ['fixed', 'plastic']) {
    let c = 0;
    out[arm] = gens[arm].seconds.map((s) => (c += s || 0) / 3600);
  }
  for (const arm of ['alpha', 'beta']) {
    const offset = out.plastic[out.plastic.length - 1];
    let c = offset;
    out[arm] = gens[arm].seconds.map((s) => (c += s || 0) / 3600);
  }
  return out;
}

export function seriesFor(data, arm, metric, view) {
  const src = metric.topo ? data.topo[arm].columns : data.gens[arm];
  const key = metric[view] || metric.pop || metric.elite;
  return { x: src.gen, y: src[key] || [], key };
}

export function stageRuns(stages, xs) {
  const runs = [];
  let start = 0;
  for (let i = 1; i <= stages.length; i++) {
    if (i === stages.length || stages[i] !== stages[start]) {
      runs.push({ stage: stages[start], x0: xs[start], x1: xs[i - 1], g0: start, g1: i - 1 });
      start = i;
    }
  }
  return runs;
}

export async function render(root) {
  const data = await loadSeries();
  const p = params();
  const state = {
    metric: p.get('metric') || 'comfort',
    view: p.get('view') || 'elite',
    smooth: Number(p.get('smooth') || 101),
    x: p.get('x') || 'gen',
    arms: (p.get('arms') || 'fixed,plastic,alpha,beta').split(',').filter((a) => ARMS[a]),
  };
  const hours = hoursAxis(data.gens);
  root.append(pageHead('Evolution',
    'Every generation of both arms. Both started from the same seeded founders (seed 31029) and saw identical selection rooms whenever they were on the same stage. They differ in one setting: whether a controller may rewire itself during its lifetime. Circuit metrics come from replaying every breeding step from the founders, which the explorer checks against all 366,000 lineage rows and both final checkpoints.'));

  const metricSel = select(groupedMetrics(), state.metric, (v) => { state.metric = v; update(); });
  const viewSeg = seg(VIEWS, state.view, (v) => { state.view = v; update(); });
  const smoothSel = select([[1, 'None'], [25, '25 generations'], [101, '101 generations'], [251, '251 generations'], [501, '501 generations']], state.smooth, (v) => { state.smooth = Number(v); update(); });
  const xSeg = seg([['gen', 'Generation'], ['hours', 'Compute hours']], state.x, (v) => { state.x = v; update(); });
  const armChecks = h('div', { class: 'checks' }, Object.entries(ARMS).map(([arm, a]) => {
    const input = h('input', { type: 'checkbox', checked: state.arms.includes(arm), onchange: (e) => {
      state.arms = Object.keys(ARMS).filter((k) => (k === arm ? e.target.checked : state.arms.includes(k)));
      update();
    } });
    return h('label', { class: 'chip' }, input, h('i', { class: 'key', style: { background: armColor(arm) } }), a.label);
  }));
  const controls = h('div', { class: 'controls sticky' },
    field('Metric', metricSel), field('Series', viewSeg), field('Smoothing (centred mean)', smoothSel), field('X axis', xSeg), field('Arms', armChecks));
  root.append(controls);

  const mainEl = h('div', { class: 'chart tall' });
  const stripEl = h('div', { class: 'chart', style: { height: '118px' } });
  const legendBox = h('div');
  const titleEl = h('h2');
  const noteEl = h('p', { class: 'desc' });
  const tableBox = h('div');
  const mainCard = card(null, null, h('div', { class: 'card-head' }, h('div', {}, titleEl, noteEl),
    h('button', { class: 'small', type: 'button', onclick: () => exportCSV() }, 'Download CSV')), legendBox, mainEl,
  h('p', { class: 'foot' }, 'Stage strip: the training stage each arm was on. Drag the slider or scroll on the chart to zoom; both charts stay in sync. Elite scores come from six training rooms (two per panel mode), so single generations are noisy. Smoothing averages a centred window.'),
  stripEl, tableBox);
  root.append(mainCard);

  const mainChart = chart(mainEl, () => ({}), { group: 'evo' });
  const stripChart = chart(stripEl, () => ({}), { group: 'evo' });

  function update() {
    setParams({ metric: state.metric, view: state.view, smooth: state.smooth, x: state.x, arms: state.arms.join(',') });
    const metric = METRICS.find((m) => m.key === state.metric) || METRICS[0];
    const view = metric[state.view] ? state.view : (metric.pop ? 'pop' : 'elite');
    const viewName = VIEWS.find(([v]) => v === view)[1];
    titleEl.textContent = `${metric.label} · ${viewName.toLowerCase()}`;
    noteEl.textContent = metric[state.view] ? describe(metric) : `${VIEWS.find(([v]) => v === state.view)[1]} is not recorded for this metric; showing ${viewName.toLowerCase()}. ${describe(metric)}`;
    const arms = state.arms;
    legendBox.replaceChildren(legend(arms.map((a) => ({ label: ARMS[a].label, color: armColor(a) }))));
    const xsFor = (arm) => (state.x === 'hours' ? hours[arm] : data.gens[arm].gen);
    const built = arms.map((arm) => {
      const s = seriesFor(data, arm, metric, view);
      const ys = smooth(s.y, state.smooth);
      const xs = state.x === 'hours' ? s.x.map((g) => hours[arm][g - data.gens[arm].gen[0]]) : s.x;
      return { arm, pts: xs.map((x, i) => [x, ys[i] == null ? null : +ys[i].toFixed(5)]) };
    });
    mainChart.render((t) => ({
      ...base(t, { grid: { left: 64, right: 24, top: 22, bottom: 70 } }),
      xAxis: xValue(t, { name: state.x === 'hours' ? 'Summed generation time (hours)' : 'Generation', min: 'dataMin', max: 'dataMax',
        axisLabel: { color: t.text2, hideOverlap: true, formatter: state.x === 'hours' ? (v) => v.toFixed(1) : (v) => Math.round(v).toLocaleString('en-US') } }),
      yAxis: yValue(t, { min: metric.min, max: metric.maxv, scale: metric.min == null,
        axisLabel: { color: t.text2, formatter: metric.fmt === pct ? (v) => Math.round(v * 100) + '%' : undefined } }),
      dataZoom: zoom(t),
      tooltip: { ...base(t).tooltip, formatter: (ps) => {
        const x = ps[0]?.value?.[0];
        const head = state.x === 'hours' ? `${(+x).toFixed(2)} h` : `Generation ${Math.round(x).toLocaleString('en-US')}`;
        return tt(head, ps.map((q) => ({ color: armColor(q.seriesId), label: ARMS[q.seriesId].label, value: metric.fmt(q.value[1]) })));
      } },
      series: built.map((b, i) => line(ARMS[b.arm].label, b.pts, armColor(b.arm), {
        id: b.arm, sampling: 'lttb', connectNulls: false,
        markLine: i === 0 && metric.threshold != null ? { symbol: 'none', silent: true, label: { color: t.text2, formatter: metric.tlabel, position: 'insideEndTop', fontSize: 11 },
          lineStyle: { color: t.series[3], type: [6, 4], width: 1.5 }, data: [{ yAxis: metric.threshold }] } : undefined,
      })),
    }));
    stripChart.render((t) => {
      const cats = arms.slice().reverse();
      const runs = [];
      for (const arm of cats) {
        const g = data.gens[arm];
        for (const r of stageRuns(g.stage, xsFor(arm))) runs.push({ arm, ...r, gen0: g.gen[r.g0], gen1: g.gen[r.g1] });
      }
      return {
        ...base(t, { grid: { left: 64, right: 24, top: 4, bottom: 22 } }),
        tooltip: { trigger: 'item', ...tooltipItem(t), formatter: (q) => {
          const r = runs[q.dataIndex];
          return tt(`${ARMS[r.arm].label} · stage ${r.stage}`, [{ label: 'Generations', value: `${r.gen0.toLocaleString('en-US')}–${r.gen1.toLocaleString('en-US')}` }, { label: 'Count', value: (r.gen1 - r.gen0 + 1).toLocaleString('en-US') }]);
        } },
        xAxis: xValue(t, { min: 'dataMin', max: 'dataMax', axisLabel: { show: false }, axisLine: { show: false } }),
        yAxis: { type: 'category', data: cats.map((a) => ARMS[a].short), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
        dataZoom: [{ type: 'inside', filterMode: 'none' }],
        series: [{
          type: 'custom', data: runs.map((r) => [r.x0, r.x1, cats.indexOf(r.arm), r.stage]),
          encode: { x: [0, 1], y: 2 },
          renderItem: (params, api) => {
            const a = api.coord([api.value(0), api.value(2)]);
            const b = api.coord([api.value(1), api.value(2)]);
            const height = api.size([0, 1])[1] * 0.62;
            const x = a[0], w = Math.max(1, b[0] - a[0]);
            const stage = api.value(3);
            const rect = echarts.graphic.clipRectByRect({ x, y: a[1] - height / 2, width: w, height }, {
              x: params.coordSys.x, y: params.coordSys.y, width: params.coordSys.width, height: params.coordSys.height });
            if (!rect) return null;
            const label = `Stage ${stage}`;
            const fits = rect.width > label.length * 6.5 + 12;
            return { type: 'group', children: [
              { type: 'rect', shape: { ...rect, r: 3 }, style: { fill: getComputedStyle(document.documentElement).getPropertyValue(STAGE_FILL[stage - 1]).trim(), stroke: t.surface1, lineWidth: 2 } },
              fits ? { type: 'text', style: { x: rect.x + 6, y: rect.y + rect.height / 2, text: label, fill: stage >= 2 ? '#ffffff' : '#0b0b0b', fontSize: 11, verticalAlign: 'middle', fontFamily: t.font } } : null,
            ].filter(Boolean) };
          },
        }],
      };
    });
    tableBox.replaceChildren(tableToggle(() => binnedTable(built, metric), 'Show binned table (every 250 generations)'));
  }

  function exportCSV() {
    const metric = METRICS.find((m) => m.key === state.metric);
    const rows = [];
    for (const arm of state.arms) {
      for (const view of ['elite', 'pop', 'max']) {
        if (!metric[view]) continue;
        const s = seriesFor(data, arm, metric, view);
        s.x.forEach((g, i) => rows.push({ arm, generation: g, series: view, value: s.y[i] }));
      }
    }
    downloadCSV(`temper-v3-${metric.key}.csv`, [{ key: 'arm' }, { key: 'generation' }, { key: 'series' }, { key: 'value' }], rows);
  }

  update();

  // ── mechanism cards ────────────────────────────────────────────────
  root.append(thresholdCard(data));
  root.append(sensesCard(data));
  root.append(rulesCard(data));
}

function tooltipItem(t) {
  return { confine: true, backgroundColor: t.surface1, borderColor: t.borderStrong, borderWidth: 1, padding: [8, 10], textStyle: { color: t.text1, fontSize: 12 }, extraCssText: 'box-shadow:0 6px 24px rgba(0,0,0,.14);border-radius:8px;' };
}

function describe(m) {
  const notes = {
    survival: 'Fraction of the six training rooms the controller survived. Promotion needs at least 80% survival and 35% comfort from the generation elite.',
    comfort: 'Share of scheduled ticks with the room at 23–25 °C. An early death forfeits every remaining tick.',
    excursion: 'Mean distance outside the comfort band, per lived tick.',
    neural: 'Neuron-ticks, edge-ticks, spikes, deliveries and structural edits, priced by the run config. Averaged over surviving trials only.',
    threshold: 'An inherited gene. Each sensory or association synapse starts at weight 0.5, so a threshold below 0.5 lets any single active input fire a neuron. Trace drive (≤ +0.35) and consolidation can then never change whether it fires.',
    below: 'Share of the population whose threshold is below the weight of one synapse.',
    seconds: 'Wall-clock seconds for the generation, including validation every third generation.',
    transfers: 'Controllers alive at midlife (tick 48) that adopted a teacher’s rewiring rule.',
  };
  return notes[m.key] || (m.group.startsWith('Rewiring rule') ? 'Inherited rewiring-rule parameter. Under fixed wiring the rule is never used, so its drift there is neutral.' : m.group.startsWith('Live edits') ? 'Structural edits made after the midlife rule exchange, summed over the generation’s training trials. Always zero under fixed wiring.' : '');
}

function groupedMetrics() {
  const groups = {};
  for (const m of METRICS) (groups[m.group] ||= []).push([m.key, m.label]);
  return Object.entries(groups);
}

function binnedTable(built, metric) {
  const step = 250;
  const maxX = Math.max(...built.map((b) => b.pts.length ? b.pts[b.pts.length - 1][0] : 0));
  const rows = [];
  for (let g = 0; g <= maxX; g += step) {
    const row = { bin: `${g.toLocaleString('en-US')}–${(g + step - 1).toLocaleString('en-US')}` };
    for (const b of built) {
      const vals = b.pts.filter(([x]) => x >= g && x < g + step).map(([, y]) => y);
      row[b.arm] = vals.length ? mean(vals) : null;
    }
    rows.push(row);
  }
  return dataTable([{ key: 'bin', label: 'Bin (x)' }, ...built.map((b) => ({ key: b.arm, label: ARMS[b.arm].label, num: true, fmt: metric.fmt }))], rows, { sortable: false, maxHeight: '360px' });
}

function thresholdCard(data) {
  const el1 = h('div', { class: 'chart' });
  const el2 = h('div', { class: 'chart short' });
  const arms = ['fixed', 'plastic', 'alpha', 'beta'];
  const c = card('The firing threshold collapsed below one synapse in both arms',
    'Population mean threshold, smoothed over 101 generations, with the population minimum as a faint line. Below the 0.5 line, any single active excitatory synapse fires its target. The short-term trace’s fast drive and consolidation only add to weights already at or above 0.5, so they can never decide whether such a neuron fires. That is the mechanical reason those paired interventions show exactly zero difference.',
    legend([...arms.map((a) => ({ label: ARMS[a].label, color: armColor(a) }))]), el1,
    h('h3', {}, 'Share of each population with threshold below 0.5'), el2);
  setTimeout(() => {
    chart(el1, (t) => ({
      ...base(t, { grid: { left: 52, right: 24, top: 18, bottom: 34 } }),
      xAxis: xValue(t, { name: 'Generation', min: 0, max: 'dataMax' }),
      yAxis: yValue(t, { min: 0, max: 1 }),
      tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Generation ${Math.round(ps[0].value[0]).toLocaleString('en-US')}`, ps.filter((q) => !q.seriesId.endsWith('-min')).map((q) => ({ color: armColor(q.seriesId), label: ARMS[q.seriesId].label + ' mean', value: fmt.num(q.value[1], 3) }))) },
      series: arms.flatMap((arm, i) => {
        const tc = data.topo[arm].columns;
        const mean = smooth(tc.p_threshold, 101), mn = smooth(tc.p_threshold_min, 101);
        return [
          line(ARMS[arm].label, tc.gen.map((g, j) => [g, mean[j]]), armColor(arm), { id: arm, sampling: 'lttb',
            markLine: i === 0 ? { symbol: 'none', silent: true, data: [{ yAxis: 0.5, label: { formatter: 'one synapse = 0.5', position: 'insideEndTop', color: t.text2, fontSize: 11 } }, { yAxis: 0.15, label: { formatter: 'mutation floor 0.15', position: 'insideEndBottom', color: t.text2, fontSize: 11 } }],
              lineStyle: { color: t.series[3], type: [6, 4], width: 1.5 } } : undefined }),
          line(ARMS[arm].label + ' min', tc.gen.map((g, j) => [g, mn[j]]), armColor(arm), { id: arm + '-min', sampling: 'lttb', lineStyle: { width: 1, color: armColor(arm), opacity: 0.35 } }),
        ];
      }),
    }));
    chart(el2, (t) => ({
      ...base(t, { grid: { left: 52, right: 24, top: 10, bottom: 30 } }),
      xAxis: xValue(t, { min: 0, max: 'dataMax' }),
      yAxis: yValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Generation ${Math.round(ps[0].value[0]).toLocaleString('en-US')}`, ps.map((q) => ({ color: armColor(q.seriesId), label: ARMS[q.seriesId].label, value: fmt.pct(q.value[1]) }))) },
      series: arms.map((arm) => {
        const tc = data.topo[arm].columns;
        const s = smooth(tc.p_below_half, 101);
        return line(ARMS[arm].label, tc.gen.map((g, j) => [g, s[j]]), armColor(arm), { id: arm, sampling: 'lttb' });
      }),
    }));
  });
  return c;
}

function sensesCard(data) {
  const el = h('div', { class: 'chart tall' });
  let arm = 'fixed';
  const draw = () => {
    const tc = data.topo[arm].columns;
    const step = 100;
    const bins = [];
    for (let i = 0; i < tc.gen.length; i += step) bins.push(i);
    const cells = [];
    bins.forEach((start, bi) => {
      const slice = tc.p_sense_use.slice(start, start + step);
      for (let s = 0; s < SENSES.length; s++) cells.push([bi, s, +(mean(slice.map((r) => r[s])) / 20).toFixed(3)]);
    });
    const labels = bins.map((b) => tc.gen[b]);
    rec.render((t) => ({
      ...base(t, { grid: { left: 96, right: 70, top: 10, bottom: 40 } }),
      tooltip: { trigger: 'item', ...tooltipItem(t), formatter: (q) => tt(`${SENSES[q.value[1]]} · generations ${labels[q.value[0]].toLocaleString('en-US')}–${(labels[q.value[0]] + step - 1).toLocaleString('en-US')}`, [{ label: 'Population wired to this sense', value: fmt.pct(q.value[2]) }]) },
      xAxis: xCategory(t, labels.map((g) => g.toLocaleString('en-US')), { name: 'Generation (100-generation bins)', nameLocation: 'middle', nameGap: 26, splitArea: { show: false } }),
      yAxis: { type: 'category', data: SENSES, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 }, inverse: true },
      visualMap: { min: 0, max: 1, calculable: false, orient: 'vertical', right: 6, top: 'middle', itemHeight: 140, itemWidth: 10,
        text: ['100%', '0%'], textStyle: { color: t.text2, fontSize: 11 }, inRange: { color: [t.seq[0], t.seq[2], t.seq[4], t.seq[6], t.seq[7]] } },
      series: [{ type: 'heatmap', data: cells, itemStyle: { borderColor: t.surface1, borderWidth: 1 }, emphasis: { itemStyle: { borderColor: t.text1, borderWidth: 1 } } }],
    }));
  };
  const c = card('Which senses evolved circuits listen to',
    'Share of each population with at least one inherited edge from a sensory port, averaged over 100-generation bins. Click senses report which physical button was pressed on the previous tick.',
    h('div', { class: 'controls' }, field('Arm', seg([['fixed', ARMS.fixed.label], ['plastic', ARMS.plastic.label]], arm, (v) => { arm = v; draw(); }))), el);
  const rec = { render: null };
  setTimeout(() => { Object.assign(rec, chart(el, () => ({}))); draw(); });
  return c;
}

function rulesCard(data) {
  const keys = [['r_interval', 'Edit interval (ticks)'], ['r_distress_bias', 'Distress bias'], ['r_growth', 'Growth probability'], ['r_neuron_chance', 'Neuron add/retire chance'], ['r_weak_trace', 'Weak-trace prune cutoff']];
  const arms = ['fixed', 'plastic', 'alpha', 'beta'];
  const grid = h('div', { class: 'grid three' });
  const c = card('Inherited rewiring rules drifted in both arms',
    'Population means, smoothed over 101 generations. Fixed wiring never uses these genes. Its drift is unselected, which makes it a useful null for the rewiring arm.',
    legend(arms.map((a) => ({ label: ARMS[a].label, color: armColor(a) }))), grid);
  setTimeout(() => {
    for (const [key, label] of keys) {
      const el = h('div', { class: 'chart short' });
      grid.append(h('div', {}, h('h3', {}, label), el));
      chart(el, (t) => ({
        ...base(t, { grid: { left: 46, right: 12, top: 10, bottom: 28 } }),
        xAxis: xValue(t, { min: 0, max: 'dataMax' }), yAxis: yValue(t, { scale: true }),
        tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Generation ${Math.round(ps[0].value[0]).toLocaleString('en-US')}`, ps.map((q) => ({ color: armColor(q.seriesId), label: ARMS[q.seriesId].label, value: fmt.num(q.value[1], 3) }))) },
        series: arms.map((arm) => {
          const g = data.gens[arm];
          const s = smooth(g[key], 101);
          return line(ARMS[arm].label, g.gen.map((x, i) => [x, s[i]]), armColor(arm), { id: arm, sampling: 'lttb' });
        }),
      }));
    }
  });
  return c;
}
