import {
  ARMS, api, armColor, base, card, chart, dataTable, field, fmt, h, legend, line, link, pageHead, params, select,
  setParams, stat, tt, xValue, yValue, errorBox, badge,
} from './core.js';

const LIMITS = { fixed: 8832, plastic: 9479, alpha: 9985, beta: 10003 };

export async function render(root) {
  const summary = await api.get('/api/summary');
  for (const arm of Object.keys(LIMITS)) LIMITS[arm] = summary.runs[arm].generations - 1;
  const p = params();
  const state = { arm: p.get('arm') || 'fixed', gen: Number(p.get('gen') ?? 8775), id: p.get('id') || '' };
  if (state.id && /^g\d{6}-\d{3}$/.test(state.id)) state.gen = Number(state.id.slice(1, 7));

  root.append(pageHead('Lineage',
    'Every evaluated controller: its parent, the teacher whose rewiring rule it adopted at midlife, its inherited rule and its training scores. Click a row to trace its ancestry back through the generations. The branch arms share the rewiring run’s history up to generation 9,479.'));

  const armSel = select(Object.entries(ARMS).map(([k, a]) => [k, a.label]), state.arm, (v) => { state.arm = v; state.gen = Math.min(state.gen, LIMITS[v]); slider.max = LIMITS[v]; genIn.max = LIMITS[v]; load(); });
  const genIn = h('input', { type: 'number', min: 0, max: LIMITS[state.arm], value: state.gen, style: { width: '110px' } });
  const slider = h('input', { type: 'range', min: 0, max: LIMITS[state.arm], value: state.gen, style: { width: 'min(420px, 60vw)' } });
  const idIn = h('input', { type: 'search', placeholder: 'g008775-000', size: 14, spellcheck: 'false' });
  genIn.addEventListener('change', () => { state.gen = clamp(+genIn.value); load(); });
  slider.addEventListener('input', () => { genIn.value = slider.value; });
  slider.addEventListener('change', () => { state.gen = clamp(+slider.value); load(); });
  const clamp = (g) => Math.max(0, Math.min(LIMITS[state.arm], Math.round(g || 0)));
  root.append(h('div', { class: 'controls sticky' },
    field('Arm', armSel), field('Generation', genIn),
    field('Scrub', slider),
    h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => { state.gen = clamp(state.gen - 1); load(); } }, '← Previous'), h('button', { type: 'button', onclick: () => { state.gen = clamp(state.gen + 1); load(); } }, 'Next →')),
    h('form', { class: 'row', onsubmit: (e) => { e.preventDefault(); const v = idIn.value.trim(); if (/^g\d{6}-\d{3}$/.test(v)) { state.id = v; state.gen = clamp(+v.slice(1, 7)); load(); } } }, field('Find controller', idIn), h('button', { type: 'submit' }, 'Go')),
  ));

  const shortcuts = h('div', { class: 'row', style: { marginBottom: '12px' } }, h('span', { class: 'muted' }, 'Jump to:'),
    ...[
      ['fixed', summary.passer.id, 'stage 3 pass'], ['fixed', summary.champion.parent, 'champion’s parent'],
      ['fixed', `g008776-000`, 'last stage 3 generation'], ['fixed', `g008777-000`, 'first stage 4 generation'],
      ...summary.runs.plastic.archive.map((a) => ['plastic', a.id, 'rewiring finalist']),
      ...summary.runs.fixed.archive.slice(0, 3).map((a) => ['fixed', a.id, 'fixed finalist']),
    ].map(([arm, id, what]) => h('a', { href: link('lineage', { arm, id }), class: 'button small', onclick: (e) => { e.preventDefault(); state.arm = arm; armSel.value = arm; state.id = id; state.gen = +id.slice(1, 7); load(); } }, `${id} · ${what}`)));
  root.append(shortcuts);

  const genBox = h('div');
  const indBox = h('div');
  root.append(h('div', { class: 'split' }, genBox, indBox));

  let loadToken = 0;
  async function load() {
    const mine = ++loadToken;
    genIn.value = state.gen; slider.value = state.gen;
    setParams({ arm: state.arm, gen: state.gen, id: state.id || null });
    genBox.style.opacity = 0.6;
    try {
      const d = await api.fresh(`/api/generation?arm=${state.arm}&gen=${state.gen}`);
      if (mine !== loadToken) return;
      genBox.replaceChildren(generationCard(d, (id) => { state.id = id; setParams({ id }); showIndividual(); tableRef?.redraw(); }));
      if (!state.id || +state.id.slice(1, 7) !== state.gen) state.id = d.summary?.elite || d.rows[0]?.id;
      showIndividual();
    } catch (err) {
      genBox.replaceChildren(errorBox(err));
    } finally { genBox.style.opacity = 1; }
  }
  let tableRef = null;

  function generationCard(d, onPick) {
    const s = d.summary;
    const rows = d.rows.map((r) => ({
      id: r.id, parent: r.parent, donor: r.donor?.id, ...r.score,
      alive: r.score.ticks_alive, interval: r.rule.interval, distress: r.rule.distress_bias, growth: r.rule.growth, neuron: r.rule.neuron_chance, weak: r.rule.weak_trace,
      edits: Object.values(r.score.post_exchange_edits || {}).reduce((a, b) => a + b, 0), elite: s && r.id === s.elite,
    }));
    const stage4 = s?.stage === 4;
    const cols = [
      { key: 'id', label: 'Controller', render: (r) => h('span', { class: 'mono' }, r.id, r.elite ? ' ★' : '') },
      { key: 'parent', label: 'Parent', render: (r) => h('span', { class: 'mono muted' }, r.parent || 'founder') },
      { key: 'donor', label: 'Teacher', render: (r) => h('span', { class: 'mono muted' }, r.donor || '—') },
      ...(stage4 ? [{ key: 'alive', label: 'Ticks alive', num: true, fmt: fmt.int }] : [
        { key: 'survival', label: 'Survival', num: true, fmt: (v) => fmt.pct(v, 0) },
        { key: 'comfort', label: 'Comfort', num: true, fmt: (v) => fmt.pct(v) }]),
      { key: 'excursion', label: 'Excursion °C', num: true, fmt: (v) => fmt.num(v) },
      { key: 'mean_ticks', label: 'Mean ticks', num: true, fmt: (v) => fmt.num(v, 1) },
      { key: 'neural', label: 'Neural cost', num: true, fmt: fmt.int },
      { key: 'energy', label: 'Energy', num: true, fmt: (v) => fmt.num(v, 1) },
      { key: 'transfers', label: 'Rule transfers', num: true },
      { key: 'edits', label: 'Post-exchange edits', num: true },
      { key: 'interval', label: 'Rule interval', num: true },
      { key: 'growth', label: 'Growth', num: true, fmt: (v) => fmt.num(v, 3) },
      { key: 'weak', label: 'Weak trace', num: true, fmt: (v) => fmt.num(v, 3) },
    ];
    tableRef = dataTable(cols, rows, { onRow: (r) => onPick(r.id), selected: (r) => r.id === state.id, sortable: true });
    return card(`Generation ${d.gen.toLocaleString('en-US')} · ${ARMS[d.arm].label}`,
      s ? `Stage ${s.stage}. Elite ★ ${s.elite}. ${s.pareto_size != null ? `First Pareto front: ${s.pareto_size} controllers. ` : ''}${s.transfer_events} rule transfers. ${fmt.num(s.seconds, 2)} s to evaluate.` : 'No summary row for this generation.',
      tableRef,
      h('p', { class: 'foot' }, stage4 ? 'Stage 4: one shared, uncapped room per generation, ranked by ticks alive.' : 'Training scores come from six rooms per controller (two per panel mode, same rooms for the whole generation). Selection ranks Pareto fronts over survival, comfort, neural cost and energy.'));
  }

  async function showIndividual() {
    const id = state.id;
    if (!id) return;
    indBox.replaceChildren(card(id, 'Loading ancestry…'));
    try {
      const d = await api.fresh(`/api/individual?arm=${state.arm}&id=${id}`);
      if (state.id !== id) return;
      indBox.replaceChildren(...individualPanel(d, state.arm));
    } catch (err) { indBox.replaceChildren(card(id, null, errorBox(err))); }
  }

  load();
}

function individualPanel(d, arm) {
  const r = d.record;
  const s = r.score;
  const anc = d.ancestors;
  const parts = [];
  const gen = +r.id.slice(1, 7);
  const stage4 = s.ticks_alive != null;
  parts.push(card(null, null,
    h('div', { class: 'row' }, h('h2', { class: 'mono', style: { margin: 0 } }, r.id), d.elite_of_generation && badge('generation elite', 'good')),
    h('div', { class: 'stats', style: { marginTop: '10px' } },
      stage4 ? stat('Ticks alive', fmt.int(s.ticks_alive), 'stage 4 room') : stat('Survival', fmt.pct(s.survival, 0), `${s.trials} training rooms`),
      stage4 ? stat('Death', r.trial?.death?.replace('_', ' ') || '—', `${r.trial?.presses ?? '—'} presses`) : stat('Comfort', fmt.pct(s.comfort), `excursion ${fmt.num(s.excursion)} °C`)),
    h('dl', { class: 'kv' },
      h('dt', {}, 'Parent'), h('dd', { class: 'mono' }, r.parent || 'founder'),
      h('dt', {}, 'Teacher'), h('dd', { class: 'mono' }, r.donor?.id || 'none (unassisted founder)'),
      h('dt', {}, 'Rule (own)'), h('dd', { class: 'mono' }, ruleText(r.rule)),
      r.donor && h('dt', {}, 'Rule (adopted)'), r.donor && h('dd', { class: 'mono' }, ruleText(r.donor.rule)),
      h('dt', {}, 'Children'), h('dd', {}, d.children.length ? d.children.join(', ') : 'none in the next generation'),
      h('dt', {}, 'Pupils'), h('dd', {}, d.pupils.length ? `${d.pupils.length} controllers adopted its rule` : 'none')),
    h('div', { class: 'row', style: { marginTop: '12px' } },
      h('a', { class: 'button small', href: link('circuits', { arm, id: r.id }) }, 'Open circuit'),
      h('a', { class: 'button small', href: link('lab', { arm, id: r.id, stage: stage4 ? 4 : 3, mode: 'remap', seed: 42, max: 600 }) }, 'Run in room lab')),
  ));
  if (anc.length) {
    const el = h('div', { class: 'chart short' });
    const pts = anc.map((a) => [+a.id.slice(1, 7), a]).reverse();
    parts.push(card(`Direct ancestry (${anc.length} generations back)`,
      stage4 ? 'Ticks alive for each direct ancestor (log scale).' : 'Training survival and comfort of each direct ancestor. Elites of a generation are often copied unchanged, so long flat runs mean an unmutated line.',
      !stage4 && legend([{ label: 'Survival', color: 'var(--series-1)' }, { label: 'Comfort', color: 'var(--series-2)' }]), el,
      h('details', { class: 'more' }, h('summary', {}, 'List ancestors'), h('div', { class: 'chips-list' }, anc.slice(0, 200).map((a) => h('a', { href: link('lineage', { arm, id: a.id }) }, a.id))))));
    setTimeout(() => chart(el, (t) => ({
      ...base(t, { grid: { left: 48, right: 14, top: 10, bottom: 28 } }),
      xAxis: xValue(t, { min: 'dataMin', max: gen }),
      yAxis: stage4 ? yValue(t, { type: 'log', min: 10 }) : yValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      tooltip: { ...base(t).tooltip, formatter: (ps) => { const a = pts[ps[0].dataIndex][1]; return tt(a.id, stage4 ? [{ label: 'Ticks alive', value: fmt.int(a.ticks_alive) }] : [{ color: t.series[0], label: 'Survival', value: fmt.pct(a.survival, 0) }, { color: t.series[1], label: 'Comfort', value: fmt.pct(a.comfort) }, { label: 'Teacher', value: a.donor || '—' }]); } },
      series: stage4 ? [line('Ticks alive', pts.map(([g, a]) => [g, Math.max(1, a.ticks_alive || 1)]), t.series[0], { step: 'end' })]
        : [line('Survival', pts.map(([g, a]) => [g, a.survival]), t.series[0], { step: 'end' }), line('Comfort', pts.map(([g, a]) => [g, a.comfort]), t.series[1], { step: 'end' })],
    })));
  }
  if (r.post_exchange?.some((x) => Object.keys(x.edits || {}).length)) {
    parts.push(card('Edits after the midlife rule exchange', null, dataTable([{ key: 'seed', label: 'Room seed' }, { key: 'edits', label: 'Edits', render: (x) => Object.entries(x.edits).map(([k, v]) => `${k.replace('_', ' ')} ×${v}`).join(', ') || 'none' }],
      r.post_exchange.map((x) => ({ seed: String(x.seed), edits: x.edits })), { sortable: false })));
  }
  return parts;
}

function ruleText(rule) {
  if (!rule) return '—';
  return `interval ${rule.interval} · distress ${rule.distress_bias.toFixed(3)} · growth ${rule.growth.toFixed(3)} · neuron ${rule.neuron_chance.toFixed(3)} · weak trace ${rule.weak_trace.toFixed(3)}`;
}
