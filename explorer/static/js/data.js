import {
  ARMS, api, armColor, badge, base, card, chart, dataTable, fmt, h, legend, pageHead, tt, xValue, errorBox,
} from './core.js';

const time = (s) => new Date(s * 1000).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });

export async function render(root) {
  const [summary, gens, topo] = await Promise.all([api.get('/api/summary'), api.get('/api/generations'), api.get('/api/topology')]);
  const [held, endu, life] = await Promise.all([api.get('/api/heldout').catch((e) => e), api.get('/api/endurance').catch((e) => e), api.get('/api/life-meta').catch((e) => e)]);
  const R = summary.runs;
  root.append(pageHead('Runs & data', 'Where every number in this explorer comes from, how the runs unfolded, and which checks the explorer ran before trusting its own computations.'));

  // ── timeline ───────────────────────────────────────────────────────
  const sumSec = (arm, from, to = Infinity) => gens[arm].gen.reduce((acc, g, i) => (g >= from && g <= to ? acc + (gens[arm].seconds[i] || 0) : acc), 0);
  const T = summary.timed.status;
  const plasticEnd = R.plastic.status.updated;
  const contDur = sumSec('plastic', T.generation);
  const fixedPause = 1795993688.36; // runs/v3-fixed-wiring-eight-hour.log: paused at generation 8,777
  const fixedEnd = R.fixed.status.updated;
  const s4dur = sumSec('fixed', 8777) + (life instanceof Error ? 0 : 336208 / 2500);
  const bars = [
    { row: 'Rewiring', label: 'Timed 8-hour run (selection + held-out evaluation)', start: T.started, end: T.updated, arm: 'plastic', note: `${fmt.int(T.generation)} generations, then ${T.final_batches} locked batches` },
    { row: 'Rewiring', label: 'Continued until stage 3 mastery (never reached)', start: plasticEnd - contDur, end: plasticEnd, arm: 'plastic', est: true, note: `generations ${fmt.int(T.generation)}–${fmt.int(R.plastic.generations - 1)}; start estimated from summed generation time` },
    { row: 'Branch α', label: 'Branch α from the generation 9,480 checkpoint', start: plasticEnd + 60, end: R.alpha.status.updated, arm: 'alpha', est: true, note: `to generation ${fmt.int(R.alpha.generations - 1)}` },
    { row: 'Branch β', label: 'Branch β from the generation 9,480 checkpoint', start: plasticEnd + 60, end: R.beta.status.updated, arm: 'beta', est: true, note: `to generation ${fmt.int(R.beta.generations - 1)}` },
    { row: 'Fixed wiring', label: 'Selection until stage 3 mastery', start: R.fixed.status.started, end: fixedPause, arm: 'fixed', note: 'a watcher requested a stop once stage 3 was mastered at generation 8,775' },
    { row: 'Fixed wiring', label: 'Stage 4 endurance', start: fixedEnd - s4dur, end: fixedEnd, arm: 'fixed', est: true, note: 'about 3 minutes; stopped by hand with the record holder alive' },
  ];
  const tEl = h('div', { class: 'chart', style: { height: '230px' } });
  root.append(card('How the runs unfolded', 'Wall-clock timeline on the night of 29–30 November. Solid bars use recorded times. Faded bars have an estimated start, inferred from summed generation durations, because resumed runs did not record one.', legend(Object.entries(ARMS).map(([k, a]) => ({ label: a.label, color: armColor(k), kind: 'sw' }))), tEl));
  const rows = ['Fixed wiring', 'Branch β', 'Branch α', 'Rewiring'];
  setTimeout(() => chart(tEl, (t) => ({
    ...base(t, { grid: { left: 100, right: 24, top: 8, bottom: 34 } }),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const b = bars[q.dataIndex]; return tt(b.label, [{ label: 'Start', value: (b.est ? '≈ ' : '') + time(b.start) }, { label: 'End', value: time(b.end) }, { label: 'Duration', value: fmt.hours(b.end - b.start) }, { label: 'Note', value: b.note }]); } },
    xAxis: xValue(t, { type: 'time', min: (R.plastic.status.started - 1200) * 1000, max: (R.alpha.status.updated + 1200) * 1000, axisLabel: { color: t.text2, formatter: '{HH}:{mm}' } }),
    yAxis: { type: 'category', data: rows, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2 } },
    series: [{ type: 'custom', data: bars.map((b) => [b.start * 1000, b.end * 1000, rows.indexOf(b.row)]), encode: { x: [0, 1], y: 2 }, renderItem: (pp, api) => {
      const b = bars[pp.dataIndex];
      const s = api.coord([api.value(0), api.value(2)]), e = api.coord([api.value(1), api.value(2)]);
      const hh = api.size([0, 1])[1] * 0.5;
      return { type: 'rect', shape: { x: s[0], y: s[1] - hh / 2, width: Math.max(3, e[0] - s[0]), height: hh, r: 4 }, style: { fill: armColor(b.arm), opacity: b.est ? 0.55 : 1, stroke: t.surface1, lineWidth: 2 } };
    } }],
  })));

  // ── integrity checks ───────────────────────────────────────────────
  const checks = [
    ['Breeding replay, fixed wiring', topo.fixed.check.verified_against_checkpoint, `Re-bred ${fmt.int(topo.fixed.check.generations)} generations from the founders. Every lineage row matched (parent, teacher, rule), and the final population equals the saved checkpoint.`],
    ['Breeding replay, live rewiring', topo.plastic.check.verified_against_checkpoint, `Same check over ${fmt.int(topo.plastic.check.generations)} generations.`],
    ['Held-out reproduction', held instanceof Error ? null : Object.values(held.reproduction).every((r) => r.exact), held instanceof Error ? 'still computing' : 'Current code re-ran the rewiring finalists and baselines on all locked rooms; totals match the original run.'],
    ['Champion replay', life instanceof Error ? null : life.alive_at_record, life instanceof Error ? 'still computing' : `Replayed ${summary.champion.id} in its room: alive at the recorded ${fmt.int(life.record)} ticks, and ${life.death ? `died at ${fmt.int(life.died_at)}` : `still alive at ${fmt.int(life.ticks)}`}.`],
    ['Instrumented simulator', true, 'Before computing caches, the explorer’s spike-recording simulator was checked against the canonical lifetime function on matched rooms and conditions (identical survival, death, ticks, comfort, excursion, energy, neural cost, presses).'],
  ];
  root.append(card('Integrity checks', null, dataTable([
    { key: 'name', label: 'Check' }, { key: 'ok', label: 'Result', render: (r) => (r.ok == null ? badge('pending') : r.ok ? badge('passed', 'good') : badge('failed', 'bad')) }, { key: 'detail', label: 'Detail', render: (r) => h('span', { style: { whiteSpace: 'normal' } }, r.detail) },
  ], checks.map(([name, ok, detail]) => ({ name, ok, detail })), { sortable: false })));

  // ── runs ───────────────────────────────────────────────────────────
  const runCard = (arm, meta, extra) => {
    const c = meta.config;
    const archive = meta.archive.map((a) => ({ id: a.id, ...a.score, threshold: a.genes.threshold, nodes: Object.keys(a.genes.nodes).length, edges: a.genes.edges.length }));
    return card(ARMS[arm]?.label || arm, null,
      h('dl', { class: 'kv' },
        h('dt', {}, 'Directory'), h('dd', { class: 'mono' }, meta.path),
        h('dt', {}, 'Started'), h('dd', {}, meta.status.started_at),
        h('dt', {}, 'Last update'), h('dd', {}, `${time(meta.status.updated)} · ${meta.status.status}`),
        h('dt', {}, 'Generations'), h('dd', {}, fmt.int(meta.generations)),
        h('dt', {}, 'Stage promotions'), h('dd', {}, meta.promotions.map((p) => `→ stage ${p.stage} after generation ${fmt.int(p.after_generation)}`).join(' · ') || 'none'),
        h('dt', {}, 'Mastered stages'), h('dd', {}, meta.mastered.join(', ') || 'none'),
        h('dt', {}, 'Settings'), h('dd', {}, `seed ${c.seed}, population ${c.population}, ${c.workers} workers, ${c.selection_repeats}× rooms per mode per generation, validation every ${c.validation_every}, archive ${c.archive_size}${c.brain.fixed_wiring ? ', fixed_wiring true' : ''}${c.branch ? `, branch ${c.branch.name} from ${c.branch.fork_generation}` : ''}`),
        extra),
      h('h3', {}, 'Validation finalists (nine validation rooms each)'),
      dataTable([{ key: 'id', label: 'Finalist' }, { key: 'survival', label: 'Survival', num: true, fmt: (v) => fmt.pct(v, 1) }, { key: 'comfort', label: 'Comfort', num: true, fmt: (v) => fmt.pct(v, 1) },
        { key: 'neural', label: 'Neural', num: true, fmt: fmt.int }, { key: 'energy', label: 'Energy', num: true, fmt: (v) => fmt.num(v, 1) }, { key: 'threshold', label: 'Threshold', num: true, fmt: (v) => fmt.num(v, 3) },
        { key: 'nodes', label: 'Hidden', num: true }, { key: 'edges', label: 'Edges', num: true }], archive, { sortable: true }));
  };
  root.append(h('div', { class: 'grid two' },
    runCard('fixed', R.fixed, [h('dt', {}, 'Endurance record'), h('dd', {}, `${summary.champion_record.id}: ${fmt.int(summary.champion_record.ticks_alive)} ticks (generation ${fmt.int(summary.champion_record.generation)})`)]),
    runCard('plastic', R.plastic, [h('dt', {}, 'Held-out batches'), h('dd', {}, `${summary.timed.status.final_batches} × 9 rooms (timed snapshot in timed-evaluation/)`)])));

  root.append(card('Configuration', 'Both arms used the same configuration, apart from the fixed_wiring flag and the branch settings. The room and cost settings shared by every run:', h('pre', { class: 'code' }, JSON.stringify({ room: R.fixed.config.room, brain: R.fixed.config.brain, ticks: R.fixed.config.ticks, promote_survival: R.fixed.config.promote_survival, promote_comfort: R.fixed.config.promote_comfort }, null, 2).replace(/\[\s+([^\]]+?)\s+\]/g, (m, inner) => '[' + inner.replace(/\s+/g, ' ') + ']').replace(/\{\s+("[a-z_]+": [0-9.]+,?\s+){1,6}\}/g, (m) => m.replace(/\s+/g, ' ')))));

  root.append(card('Original files and commands', null,
    h('ul', {},
      h('li', {}, h('a', { href: '/runfile/plastic-report', target: '_blank' }, 'Rewiring run report.md'), ' · ', h('a', { href: '/runfile/plastic-results', target: '_blank' }, 'results.json'), ' (the timed run’s held-out evaluation)'),
      h('li', {}, h('a', { href: '/runfile/fixed-report', target: '_blank' }, 'Fixed-wiring report.html'), ' (17 MB, generated earlier, covers training to generation 8,776)'),
      h('li', {}, h('a', { href: '/runfile/fixed-champion', target: '_blank' }, 'endurance-champion.json'))),
    h('pre', { class: 'code' }, [
      '# Watch the endurance champion live in its record room (terminal)',
      'python3 -m temper.v3 observe runs/v3-fixed-wiring-eight-hour --elite g008833-018',
      '# Replay a rewiring finalist with a per-tick trace',
      "python3 -m temper.v3 replay runs/v3-eight-hour g000525-005 --trace",
      '# Rebuild the explorer caches (about 10 minutes on 8 cores) and serve',
      'python3 explorer/build.py --force all',
      'python3 explorer/server.py --port 4111',
    ].join('\n'))));

  if (!(held instanceof Error)) root.append(card('Explorer computation', null, h('p', { class: 'muted' }, `Held-out re-evaluation computed ${held.computed} in ${fmt.int(held.seconds)} s. Summary built ${summary.built}.`)));
  else root.append(errorBox('Held-out cache: ' + held.message));
  if (endu instanceof Error) root.append(errorBox('Endurance cache: ' + endu.message));
}
