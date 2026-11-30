import {
  ARMS, api, armColor, base, binomTail, card, chart, fmt, h, legend, line, link, median, pageHead, smooth, stat, tt,
  xValue, yValue, badge,
} from './core.js';
import { prepare, summarize } from './heldout.js';

function finding(n, title, body, chartEl, explore) {
  return h('section', { class: 'card' }, h('div', { class: 'finding' },
    h('div', {}, h('div', { class: 'num' }, `Finding ${n}`), h('h2', {}, title), ...body,
      explore && h('p', {}, ...[].concat(explore).flatMap((e, i) => [i ? ' · ' : '', h('a', { href: e[1] }, e[0] + ' →')]))),
    h('div', {}, chartEl)));
}
const P = (...k) => h('p', {}, ...k);
const B = (t) => h('b', {}, t);

export async function render(root) {
  const [summary, gens, topo, H, life] = await Promise.all([
    api.get('/api/summary'), api.get('/api/generations'), api.get('/api/topology'), api.get('/api/heldout'), api.get('/api/life-meta')]);
  const E = await api.get('/api/endurance').catch(() => null);
  const { C, keys, short } = prepare(H);
  const all = H.rooms.stage.map((_, i) => i);
  const st3 = all.filter((i) => H.rooms.stage[i] === 3);
  const S = Object.fromEntries(keys.map((k) => [k, { all: summarize(H, C, H.controllers[k].intact, all), s3: summarize(H, C, H.controllers[k].intact, st3) }]));
  const finals = (arm) => keys.filter((k) => H.controllers[k].arm === arm && H.controllers[k].kind === 'finalist');
  const best = (arm) => finals(arm).reduce((a, b) => (S[b].all.survival > S[a].all.survival ? b : a));
  const bf = best('fixed'), bp = best('plastic');
  const champ = summary.champion.id, passer = summary.passer.id;
  const ref = S['baseline/reference'], idle = S['baseline/idle'], rnd = S['baseline/random'];
  const mcn = (a, b) => {
    const A = H.controllers[a].intact[C.survived], Bv = H.controllers[b].intact[C.survived];
    let x = 0, y = 0; for (let i = 0; i < A.length; i++) { if (A[i] && !Bv[i]) x++; else if (!A[i] && Bv[i]) y++; }
    return { x, y, p: binomTail(x, x + y) };
  };
  const sup = (s) => s.replace(/[-0-9]/g, (c) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]);
  const pstr = (p) => { if (p === 0) return `p < 10${sup('-300')}`; if (p >= 1e-4) return `p = ${p.toFixed(4)}`; const [m, e] = p.toExponential(0).split('e'); return `p ≈ ${m} × 10${sup(String(+e))}`; };
  const range = (ks, f) => { const v = ks.map(f); return `${fmt.pct(Math.min(...v))}–${fmt.pct(Math.max(...v))}`; };

  // ablations
  const paired = H.paired_rooms;
  const changed = (k, cond) => { const a = H.controllers[k].intact, b = H.controllers[k].paired?.[cond]; if (!b) return null; let n = 0, ds = 0; for (let i = 0; i < paired; i++) { if (a[C.survived][i] !== b[C.survived][i] || a[C.ticks][i] !== b[C.ticks][i] || a[C.comfort][i] !== b[C.comfort][i] || a[C.presses][i] !== b[C.presses][i]) n++; ds += a[C.survived][i] - b[C.survived][i]; } return { n, ds: 100 * ds / paired }; };
  const fixedPaired = keys.filter((k) => H.controllers[k].arm === 'fixed' && H.controllers[k].paired);
  const fixedChanged = fixedPaired.flatMap((k) => Object.keys(H.controllers[k].paired).map((c) => changed(k, c).n)).reduce((a, b) => a + b, 0);
  const inertPlastic = finals('plastic').flatMap((k) => ['no_fast_drive', 'no_consolidation'].map((c) => changed(k, c).n)).reduce((a, b) => a + b, 0);
  const rew = finals('plastic').map((k) => changed(k, 'no_rewiring'));
  const origRew = finals('plastic').map((k) => 100 * (H.original.metrics[`${k}/intact`].all.survival - H.original.metrics[`${k}/no_rewiring`].all.survival));
  const st = finals('plastic').map((k) => changed(k, 'no_short_term'));

  // training
  const firstBelow = (arm) => { const s = smooth(topo[arm].columns.p_threshold, 25); const i = s.findIndex((v) => v < 0.5); return topo[arm].columns.gen[i]; };
  const shareBelow = (arm) => { const v = topo[arm].columns.p_below_half; return v.slice(500).reduce((a, b) => a + b, 0) / (v.length - 500); };
  const promo = (arm, stage) => summary.runs[arm].promotions.find((p) => p.stage === stage)?.after_generation;
  const s3count = (arm) => gens[arm].stage.filter((s) => s === 3).length;
  const branchS3 = s3count('alpha') + s3count('beta');
  const passes = (arm) => gens[arm].stage.reduce((n, s, i) => n + (s === 3 && gens[arm].e_survival[i] >= 0.8 && gens[arm].e_comfort[i] >= 0.35), 0);
  const passIdx = gens.fixed.gen.indexOf(8775);

  root.append(pageHead('What the v3 experiment found',
    `Two eight-hour evolutionary runs of the Temper thermal room, identical except for one flag. In “${ARMS.fixed.label}”, each controller keeps its inherited circuit for life; in “${ARMS.plastic.label}”, it may grow and prune edges and neurons while it lives. Both started from the same founders and were selected on the same rooms. This page summarises what the data supports; every number is computed from the runs or from the explorer’s own re-evaluation on the same held-out rooms.`));

  root.append(h('div', { class: 'stats' },
    stat('Best held-out survival', `${fmt.pct(S[bf].all.survival)} vs ${fmt.pct(S[bp].all.survival)}`, `fixed wiring vs live rewiring, ${H.rooms.stage.length.toLocaleString('en-US')} matched rooms`),
    stat('Rooms changed by fast drive or consolidation', `0 of ${paired}`, 'in every controller of both arms'),
    stat('Endurance record', `${fmt.int(summary.champion_record.ticks_alive)} ticks`, `alive when stopped; replay alive at ${fmt.int(life.ticks)}`),
    stat('Privileged reference', `${fmt.pct(ref.all.survival, 0)} / ${fmt.pct(ref.all.comfort, 0)}`, `survival / comfort; best controller comfort ${fmt.pct(Math.max(...keys.filter((k) => !k.startsWith('baseline')).map((k) => S[k].all.comfort)))}`),
  ));

  // 1 ──────────────────────────────────────────────────────────────
  const m1 = mcn(bf, bp);
  const el1 = h('div', { class: 'chart', style: { height: '380px' } });
  root.append(finding(1, 'On unseen rooms, fixed wiring beat live rewiring at staying alive',
    [P(`Every controller faced the same ${H.rooms.stage.length.toLocaleString('en-US')} locked rooms. The fixed-wiring finalists survived ${range(finals('fixed'), (k) => S[k].all.survival)} of them, against ${range(finals('plastic'), (k) => S[k].all.survival)} for the rewiring finalists. The best fixed finalist (${bf}) survived ${fmt.pct(S[bf].all.survival)} against ${fmt.pct(S[bp].all.survival)} for the best rewiring finalist (${bp}). It survived ${m1.x.toLocaleString('en-US')} rooms the rewiring controller died in, and lost only ${m1.y.toLocaleString('en-US')} the other way (exact McNemar ${pstr(m1.p)}).`),
      P(`In stage 3 alone, the gap is smaller: ${fmt.pct(S[bf].s3.survival)} vs ${fmt.pct(S[bp].s3.survival)}. Comfort does not separate the arms (fixed ${range(finals('fixed'), (k) => S[k].all.comfort)}, rewiring ${range(finals('plastic'), (k) => S[k].all.comfort)}).`),
      h('p', { class: 'evidence' }, `Before scoring the fixed arm, the explorer re-ran the rewiring finalists and baselines with current code. It reproduced the original evaluation’s totals exactly. ${finals('fixed').length} fixed finalists include identical-behaving pairs (for example g003612-000 and g003612-008).`)],
    el1, [['Held-out details', link('heldout')], ['Head to head', link('heldout', { a: bf, b: bp })]]));
  setTimeout(() => {
    const ks = [...keys].sort((a, b) => S[b].all.survival - S[a].all.survival);
    chart(el1, (t) => ({
      ...base(t, { grid: { left: 180, right: 50, top: 4, bottom: 28 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const k = ks[q.dataIndex]; return tt(short(k), [{ label: 'Survival', value: fmt.pct(S[k].all.survival) }, { label: '95% interval', value: `${fmt.pct(S[k].all.lo)}–${fmt.pct(S[k].all.hi)}` }, { label: 'Comfort', value: fmt.pct(S[k].all.comfort) }]); } },
      xAxis: xValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', inverse: true, data: ks.map(short), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
      series: [{ type: 'bar', barWidth: 12, data: ks.map((k) => ({ value: S[k].all.survival, itemStyle: { color: H.controllers[k].arm === 'baseline' ? t.neutralMark : armColor(H.controllers[k].arm), borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: 'right', color: t.text1, fontSize: 11, formatter: (q) => fmt.pct(q.value) } }],
    }));
  });

  // 2 ──────────────────────────────────────────────────────────────
  const el2 = h('div', { class: 'chart', style: { height: '320px' } });
  const ctrl = keys.filter((k) => !k.startsWith('baseline'));
  root.append(finding(2, 'Neither arm learned the room; the reference shows it was learnable',
    [P(`Idle controllers survive ${fmt.pct(idle.all.survival)} of rooms and random pressing ${fmt.pct(rnd.all.survival)}. Evolved controllers survive ${range(ctrl, (k) => S[k].all.survival)}, so they do learn something. But they spend only ${range(ctrl, (k) => S[k].all.comfort)} of ticks in comfort. The privileged reference thermostat survives ${fmt.pct(ref.all.survival, 0)} with ${fmt.pct(ref.all.comfort)} comfort; it knows the button mapping and the delay.`),
      P(`Stage 3 is where they fail. With master power and a vent that may start off, the best stage 3 comfort of any evolved controller is ${fmt.pct(Math.max(...ctrl.map((k) => S[k].s3.comfort)))}. The reference gets ${fmt.pct(ref.s3.comfort)}.`)],
    el2, [['Where controllers fail', link('heldout')], ['Which room conditions kill', link('heldout', { feature: 'power0' })]]));
  setTimeout(() => {
    const groups = [['all', 'All rooms'], ['s3', 'Stage 3']];
    const ks = ['baseline/reference', bf, bp, champ, 'baseline/random', 'baseline/idle'];
    chart(el2, (t) => ({
      ...base(t, { grid: { left: 180, right: 40, top: 24, bottom: 28 } }),
      legend: { top: 0, left: 180, itemWidth: 12, itemHeight: 10, textStyle: { color: t.text2 }, data: groups.map((g) => g[1]) },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...base(t).tooltip, formatter: (ps) => tt(short(ks[ps[0].dataIndex]), ps.map((q) => ({ color: q.color, label: `Comfort, ${q.seriesName.toLowerCase()}`, value: fmt.pct(q.value) }))) },
      xAxis: xValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', inverse: true, data: ks.map(short), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
      series: groups.map(([g, name], j) => ({ type: 'bar', name, barWidth: 9, barGap: '25%', data: ks.map((k) => S[k][g].comfort), itemStyle: { color: j ? t.seq[6] : t.seq[3], borderRadius: [0, 3, 3, 0] } })),
    }));
  });

  // 3 ──────────────────────────────────────────────────────────────
  const el3 = h('div', { class: 'chart', style: { height: '360px' } });
  const mp = mcn(passer, bf);
  root.append(finding(3, 'The one stage 3 “mastery” was a lucky draw of six rooms',
    [P(`Promotion needs a generation elite to survive 80% of its six training rooms with 35% comfort. Fixed wiring cleared that bar exactly ${passes('fixed')} time in ${s3count('fixed').toLocaleString('en-US')} stage 3 generations, at generation 8,775 (${fmt.pct(gens.fixed.e_survival[passIdx], 0)} survival, ${fmt.pct(gens.fixed.e_comfort[passIdx])} comfort). Live rewiring never cleared it: ${s3count('plastic').toLocaleString('en-US')} stage 3 generations, plus ${branchS3.toLocaleString('en-US')} more in branches α and β.`),
      P(`On held-out rooms, that passer (${passer}) survives only ${fmt.pct(S[passer].all.survival)}, ${fmt.pct(S[passer].s3.survival)} in stage 3. That is below the best fixed finalist (McNemar ${pstr(mp.p)}). Nine controllers in that generation scored exactly the same 83% / 37.3%, even though their wiring differs. Over the passer’s previous 100 direct ancestors, the line survived anywhere from 0 to 6 of its six rooms, most often 1–3. Six rooms is too few to measure mastery.`)],
    el3, [['Generation 8,775', link('lineage', { arm: 'fixed', id: passer })], ['Elite scores over time', link('evolution', { metric: 'comfort', view: 'elite' })]]));
  setTimeout(() => {
    const pts = (arm) => gens[arm].gen.map((g, i) => (gens[arm].stage[i] === 3 ? [gens[arm].e_survival[i] + (((g * 7919) % 100) / 100 - 0.5) * 0.06, gens[arm].e_comfort[i], g] : null)).filter(Boolean);
    chart(el3, (t) => ({
      ...base(t, { grid: { left: 52, right: 20, top: 26, bottom: 40 } }),
      legend: { top: 0, right: 10, itemWidth: 10, itemHeight: 10, textStyle: { color: t.text2 }, data: [ARMS.fixed.label, ARMS.plastic.label] },
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => tt(`${q.seriesName} · generation ${q.value[2].toLocaleString('en-US')}`, [{ label: 'Elite survival', value: fmt.pct(Math.round(q.value[0] * 6) / 6, 0) }, { label: 'Elite comfort', value: fmt.pct(q.value[1]) }]) },
      xAxis: xValue(t, { min: -0.06, max: 1.06, name: 'Elite survival on six training rooms', axisLabel: { color: t.text2, formatter: (v) => (Math.abs(v * 6 - Math.round(v * 6)) < 0.01 ? Math.round(v * 100) + '%' : '') }, interval: 1 / 6 }),
      yAxis: yValue(t, { min: 0, max: 0.45, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      series: [
        { type: 'scatter', name: ARMS.plastic.label, data: pts('plastic'), symbolSize: 5, large: true, itemStyle: { color: armColor('plastic'), opacity: 0.35 } },
        { type: 'scatter', name: ARMS.fixed.label, data: pts('fixed'), symbolSize: 5, large: true, itemStyle: { color: armColor('fixed'), opacity: 0.35 },
          markArea: { silent: true, itemStyle: { color: t.bandComfort, borderColor: t.series[5], borderWidth: 1 }, label: { show: true, position: 'insideTopLeft', color: t.text2, fontSize: 11, formatter: 'promotion zone' }, data: [[{ xAxis: 0.78, yAxis: 0.35 }, { xAxis: 1.06, yAxis: 0.45 }]] } },
      ],
    }));
  });

  // 4 ──────────────────────────────────────────────────────────────
  const el4 = h('div', { class: 'chart', style: { height: '320px' } });
  root.append(finding(4, 'Evolution switched off short-term learning',
    [P(`Every sensory and association synapse starts at weight 0.5. Within ${firstBelow('fixed')} (fixed) and ${firstBelow('plastic')} (rewiring) generations, the population’s mean firing threshold fell below 0.5. Apart from brief excursions it stayed there: after generation 500, ${fmt.pct(shareBelow('fixed'), 0)} and ${fmt.pct(shareBelow('plastic'), 0)} of controllers sit below it. Any single active excitatory input then fires a neuron, so neither the trace’s fast drive (≤ +0.35) nor consolidation can change what a neuron does.`),
      P('The ablations confirm it. Switching off fast drive or consolidation changed ', B(`${inertPlastic} of ${(paired * 4).toLocaleString('en-US')}`), ' room outcomes across the rewiring finalists. Under fixed wiring, switching off any of the four mechanisms changed ', B(`${fixedChanged} of ${(paired * fixedPaired.length * 4).toLocaleString('en-US')}`), '. These controllers are fixed boolean circuits; the trace only matters to the rewiring rule, which uses it to choose what to prune.')],
    el4, [['Threshold over time', link('evolution', { metric: 'threshold', view: 'pop' })], ['Ablations', link('heldout')]]));
  setTimeout(() => chart(el4, (t) => ({
    ...base(t, { grid: { left: 46, right: 20, top: 26, bottom: 36 } }),
    legend: { top: 0, right: 10, itemWidth: 14, itemHeight: 2, textStyle: { color: t.text2 }, data: [ARMS.fixed.label, ARMS.plastic.label] },
    tooltip: { ...base(t).tooltip, formatter: (ps) => tt(`Generation ${Math.round(ps[0].value[0])}`, ps.map((q) => ({ color: q.color, label: q.seriesName, value: fmt.num(q.value[1], 3) }))) },
    xAxis: xValue(t, { min: 0, max: 1500, name: 'Generation' }),
    yAxis: yValue(t, { min: 0, max: 1 }),
    series: ['fixed', 'plastic'].map((arm, i) => { const c = topo[arm].columns; const s = smooth(c.p_threshold, 11); return line(ARMS[arm].label, c.gen.slice(0, 1501).map((g, j) => [g, s[j]]), armColor(arm), {
      markLine: i === 0 ? { symbol: 'none', silent: true, lineStyle: { color: t.series[3], type: [6, 4], width: 1.5 }, label: { color: t.text2, fontSize: 11, formatter: 'one synapse = 0.5', position: 'insideEndTop' }, data: [{ yAxis: 0.5 }] } : undefined }); }),
  })));

  // 5 ──────────────────────────────────────────────────────────────
  const el5 = h('div', { class: 'chart', style: { height: '300px' } });
  root.append(finding(5, 'Live rewiring cost survival and slowed progress',
    [P(`Freezing a rewiring finalist’s topology for its lifetime raised survival by ${rew.map((r) => fmt.pp(-r.ds, 1)).join(' and ')} on the paired rooms. The original 5,184-room evaluation found ${origRew.map((v) => fmt.pp(-v, 1)).join(' and ')}. Rewiring changed the outcome of ${rew.map((r) => r.n).join(' and ')} of ${paired} rooms, so it is active, just not helpful. Removing the short-term trace, whose only lever is prune selection here, changed ${st.map((r) => r.n).join(' and ')} rooms, with effects of mixed sign (${st.map((r) => fmt.pp(r.ds, 1)).join(', ')}).`),
      P(`During training, fixed wiring reached stage 2 after generation ${promo('fixed', 2)} and stage 3 after ${promo('fixed', 3)}. Live rewiring needed ${promo('plastic', 2)} and ${promo('plastic', 3)}.`)],
    el5, [['Ablation table', link('heldout')], ['Stage strip', link('evolution', { metric: 'survival', view: 'pop' })]]));
  setTimeout(() => {
    const rows = [];
    for (const k of finals('plastic')) for (const c of ['no_rewiring', 'no_short_term', 'no_sharing', 'no_fast_drive', 'no_consolidation']) rows.push({ k, c, ...changed(k, c) });
    const label = { no_rewiring: 'live rewiring', no_short_term: 'short-term trace', no_sharing: 'rule sharing', no_fast_drive: 'fast drive', no_consolidation: 'consolidation' };
    chart(el5, (t) => ({
      ...base(t, { grid: { left: 220, right: 60, top: 6, bottom: 34 } }),
      tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => { const r = rows[q.dataIndex]; return tt(`${r.k} · ${label[r.c]}`, [{ label: 'Survival, intact − switched off', value: fmt.pp(r.ds) }, { label: 'Rooms changed', value: `${r.n} of ${paired}` }]); } },
      xAxis: xValue(t, { name: 'Effect of having the mechanism on survival (pp)', axisLabel: { color: t.text2, formatter: (v) => (v > 0 ? '+' : '') + v } }),
      yAxis: { type: 'category', inverse: true, data: rows.map((r) => `${r.k} · ${label[r.c]}`), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
      series: [{ type: 'bar', barWidth: 10, data: rows.map((r) => ({ value: +r.ds.toFixed(3), itemStyle: { color: armColor('plastic'), borderRadius: r.ds >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3] } })),
        label: { show: true, position: 'right', color: t.text2, fontSize: 10.5, formatter: (q) => (rows[q.dataIndex].n === 0 ? 'no room changed' : fmt.pp(q.value, 1)) },
        markLine: { symbol: 'none', silent: true, lineStyle: { color: t.axis }, label: { show: false }, data: [{ xAxis: 0 }] } }],
    }));
  });

  // 6 ──────────────────────────────────────────────────────────────
  const el6 = h('div', { class: 'chart', style: { height: '320px' } });
  let gen = null;
  if (E) {
    const cols = Object.fromEntries(E.columns.map((c, i) => [c, i]));
    gen = Object.fromEntries(Object.entries(E.controllers).map(([k, c]) => [k, { reach: c.rooms[cols.ticks_alive].filter((v) => v >= 100).length / c.rooms[cols.ticks_alive].length, cap: c.rooms[cols.alive_at_cap].filter(Boolean).length / c.rooms[cols.ticks_alive].length, median: median(c.rooms[cols.ticks_alive]) }]));
  }
  root.append(finding(6, 'The endurance record is real, but it belongs to one room',
    [P(`In stage 4, all 1,120 controllers of generations 8,777–8,832 died at tick 51–52 in the shared room. In generation 8,833, controller ${champ} was still alive at ${fmt.int(summary.champion_record.ticks_alive)} ticks (${(summary.champion_record.ticks_alive / 86400).toFixed(1)} simulated days) when the run was stopped by hand. The explorer’s replay reproduces it and keeps it alive to ${fmt.int(life.ticks)} ticks.`),
      P(`It differs from its dying parent by two added edges. The room starts with master power off, and the champion keeps toggling the heater button. When the tick 48 remap moves master power onto a button it already presses, heating finally starts, with health down to about 2%. After that it holds a steady cycle (about 57% comfort) by toggling master power; the AC never runs.`),
      P(gen ? `Elsewhere it is ordinary: in ${E.rooms.seed.length} fresh stage 4 rooms it reaches the 100-tick mark in ${fmt.pct(gen[champ].reach, 0)} and survives to ${fmt.int(E.cap)} ticks in ${fmt.pct(gen[champ].cap, 0)}. The reference does so in ${fmt.pct(gen['baseline/reference'].cap, 0)}. On the stage 1–3 held-out rooms, it survives ${fmt.pct(S[champ].all.survival)}.` : `On the stage 1–3 held-out rooms it survives ${fmt.pct(S[champ].all.survival)}. (The fresh stage 4 sweep is still computing.)`)],
    el6, [['Endurance page', link('endurance')], ['Champion vs parent circuit', link('circuits', { arm: 'fixed', id: champ })]]));
  if (E) setTimeout(() => {
    const ks = Object.keys(E.controllers).sort((a, b) => gen[b].reach - gen[a].reach);
    chart(el6, (t) => ({
      ...base(t, { grid: { left: 190, right: 60, top: 24, bottom: 28 } }),
      legend: { top: 0, left: 190, itemWidth: 12, itemHeight: 10, textStyle: { color: t.text2 }, data: ['Reached 100 ticks', `Alive at ${E.cap.toLocaleString('en-US')}`] },
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, ...base(t).tooltip, formatter: (ps) => tt(E.controllers[ks[ps[0].dataIndex]].label, [...ps.map((q) => ({ color: q.color, label: q.seriesName, value: fmt.pct(q.value) })), { label: 'Median ticks alive', value: fmt.int(gen[ks[ps[0].dataIndex]].median) }]) },
      xAxis: xValue(t, { min: 0, max: 1, axisLabel: { color: t.text2, formatter: (v) => Math.round(v * 100) + '%' } }),
      yAxis: { type: 'category', inverse: true, data: ks.map((k) => (k.startsWith('baseline/') ? k.slice(9) : `${k} · ${E.controllers[k].kind === 'endurance' ? 'champion' : E.controllers[k].kind === 'stage3-pass' ? 'stage 3 pass' : E.controllers[k].arm === 'plastic' ? 'rewiring' : 'fixed'}`)), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 11 } },
      series: [
        { type: 'bar', name: 'Reached 100 ticks', barWidth: 8, barGap: '30%', data: ks.map((k) => gen[k].reach), itemStyle: { color: t.seq[3], borderRadius: [0, 3, 3, 0] } },
        { type: 'bar', name: `Alive at ${E.cap.toLocaleString('en-US')}`, barWidth: 8, data: ks.map((k) => gen[k].cap), itemStyle: { color: t.seq[6], borderRadius: [0, 3, 3, 0] } },
      ],
    }));
  });
  else el6.append(h('p', { class: 'muted' }, 'Stage 4 sweep still computing; reload in a minute.'));

  // caveats + next ──────────────────────────────────────────────────
  root.append(h('div', { class: 'grid two' },
    card('How far these results go', null, h('ul', {},
      h('li', {}, 'One run per arm, with one founder seed (31029). Arm-level differences describe these two runs. Replicate seeds would be needed to attribute them to the wiring rule itself.'),
      h('li', {}, 'Held-out survival is measured on 5,184 matched rooms. Its intervals are tight, but they reflect room-to-room variation, not run-to-run variation.'),
      h('li', {}, 'The fixed-wiring held-out numbers and the stage 4 sweep are explorer computations. They use current code, which reproduced the original evaluation exactly; they are not results from the run itself.'),
      h('li', {}, `Stage 4 ran for only a few minutes of wall-clock time; the record is bounded by the manual stop, not by a death.`),
      h('li', {}, 'The fixed-wiring validation archive contains behaviourally identical pairs, so it holds fewer distinct finalists than six.'))),
    card('What the data suggests trying', null, h('ul', {},
      h('li', {}, 'Keep the firing threshold above one synapse’s weight (raise the 0.15 mutation floor past 0.5, or start weights lower). The short-term trace and consolidation can only matter once a neuron needs more than one input.'),
      h('li', {}, 'Score promotion on more rooms per generation, or re-test the elite on fresh rooms before promoting. Six rooms let one lucky draw count as mastery.'),
      h('li', {}, 'Make stage 4 rotate rooms. A single shared room selected a controller that exploits one button layout.'),
      h('li', {}, 'Run a few seeds per arm before concluding that frozen wiring beats live rewiring.')))));
}
