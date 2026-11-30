import {
  ARMS, SENSES, api, base, card, chart, dataTable, field, fmt, h, legend, link, pageHead, params, select, setParams,
  stat, tt, errorBox, badge,
} from './core.js';
import { TYPE_COLOR, pickList } from './lab.js';

const TYPE_LABEL = { sensory_relay: 'Sensory input', excitatory_association: 'Association', inhibitory_interneuron: 'Inhibitory', disinhibitory_interneuron: 'Disinhibitory', neuromodulatory_neuron: 'Neuromodulatory', output_projection: 'Button output' };
const EFFECT_COLOR = { excitation: 'var(--neutral-mark)', inhibition: 'var(--series-2)', consolidation: 'var(--series-4)' };
const cssv = (v) => (v.startsWith('var(') ? getComputedStyle(document.documentElement).getPropertyValue(v.slice(4, -1)).trim() : v);

export async function render(root) {
  const summary = await api.get('/api/summary');
  const p = params();
  const state = { arm: p.get('arm') || 'fixed', id: p.get('id') || summary.champion.id, diff: p.get('diff') !== '0' };
  root.append(pageHead('Circuits',
    'The inherited wiring of any evaluated controller, as it starts every lifetime. Sensory ports are on the left, buttons on the right. Hidden neurons are layered by their shortest path from a sense, and neurons no sense reaches sit in the last column. Turn on “changes vs parent” to see exactly what one mutation did.'));
  const picks = pickList(summary).filter(([g]) => g !== 'Baselines');
  const pickSel = select([['', 'Quick pick…'], ...picks], '', (v) => { if (!v) return; const [a, i] = v.split('|'); armSel.value = a; idIn.value = i; go(); });
  const armSel = select(Object.entries(ARMS).map(([k, a]) => [k, a.label]), state.arm, () => {});
  const idIn = h('input', { type: 'search', value: state.id, size: 16, spellcheck: 'false' });
  const diffBox = h('input', { type: 'checkbox', checked: state.diff, onchange: () => { state.diff = diffBox.checked; setParams({ diff: state.diff ? null : '0' }); draw(); } });
  const go = () => { state.arm = armSel.value; state.id = idIn.value.trim(); setParams({ arm: state.arm, id: state.id }); load(); };
  root.append(h('form', { class: 'controls', onsubmit: (e) => { e.preventDefault(); go(); } },
    field('Quick pick', pickSel), field('Arm', armSel), field('Controller ID', idIn), h('button', { type: 'submit', class: 'primary' }, 'Show'),
    h('label', { class: 'chip' }, diffBox, 'Highlight changes vs parent')));
  const box = h('div');
  root.append(box);
  let current = null, parent = null;

  async function load() {
    box.style.opacity = 0.6;
    try {
      current = await api.get(`/api/brain?arm=${state.arm}&id=${state.id}`);
      parent = null;
      if (current.profile.parent) parent = await api.get(`/api/brain?arm=${state.arm}&id=${current.profile.parent}`).catch(() => null);
      draw();
    } catch (err) { box.replaceChildren(errorBox(err)); }
    box.style.opacity = 1;
  }

  function draw() {
    if (!current) return;
    box.replaceChildren(...view(current, state.diff ? parent : null, state.arm));
  }
  load();
}

function layout(b) {
  const genes = b.profile.genes;
  const kinds = b.kinds;
  const inputs = Object.keys(kinds).filter((n) => kinds[n] === 'sensory_relay').sort((a, c) => +a.slice(2) - +c.slice(2));
  const outputs = Object.keys(kinds).filter((n) => kinds[n] === 'output_projection').sort((a, c) => +a.slice(3) - +c.slice(3));
  const hidden = Object.keys(genes.nodes);
  const adj = new Map();
  for (const [s, t] of b.edges) { if (!adj.has(s)) adj.set(s, []); adj.get(s).push(t); }
  const depth = new Map(inputs.map((n) => [n, 0]));
  const queue = [...inputs];
  while (queue.length) {
    const n = queue.shift();
    for (const m of adj.get(n) || []) if (!depth.has(m) && kinds[m] !== 'output_projection') { depth.set(m, depth.get(n) + 1); queue.push(m); }
  }
  const maxD = Math.max(1, ...hidden.map((n) => depth.get(n) || 0));
  const layers = new Map();
  for (const n of hidden) { const d = depth.has(n) ? depth.get(n) : maxD + 1; if (!layers.has(d)) layers.set(d, []); layers.get(d).push(n); }
  const cols = Math.max(...layers.keys()) + 1;
  const pos = {};
  const W = 1000, H = 640;
  inputs.forEach((n, i) => { pos[n] = [0, (i + 0.5) * H / inputs.length]; });
  outputs.forEach((n, i) => { pos[n] = [W, H * 0.2 + (i + 0.5) * H * 0.6 / outputs.length]; });
  const typeRank = { excitatory_association: 0, neuromodulatory_neuron: 1, inhibitory_interneuron: 2, disinhibitory_interneuron: 3 };
  for (const [d, ns] of layers) {
    ns.sort((a, c) => (typeRank[kinds[a]] - typeRank[kinds[c]]) || a.localeCompare(c, undefined, { numeric: true }));
    ns.forEach((n, i) => { pos[n] = [W * d / cols, (i + 0.5) * H / ns.length]; });
  }
  return { pos, inputs, outputs, hidden, depth };
}

function view(b, parentBrain, arm) {
  const g = b.profile.genes;
  const { pos, inputs, outputs, hidden } = layout(b);
  const degree = {};
  for (const [s, t] of b.edges) { degree[s] = (degree[s] || 0) + 1; degree[t] = (degree[t] || 0) + 1; }
  const key = (e) => `${e[0]}>${e[1]}`;
  const parentEdges = parentBrain ? new Set(parentBrain.edges.map(key)) : null;
  const childEdges = new Set(b.edges.map(key));
  const added = parentEdges ? b.edges.filter((e) => !parentEdges.has(key(e))) : [];
  const removed = parentEdges ? parentBrain.edges.filter((e) => !childEdges.has(key(e))) : [];
  const parentNodes = parentBrain ? parentBrain.profile.genes.nodes : null;
  const addedNodes = parentNodes ? hidden.filter((n) => !(n in parentNodes) || parentNodes[n] !== g.nodes[n]) : [];
  const removedNodes = parentNodes ? Object.keys(parentNodes).filter((n) => !(n in g.nodes)) : [];
  const usedInputs = new Set(b.edges.map((e) => e[0]).filter((n) => b.kinds[n] === 'sensory_relay'));
  const label = (n) => (b.kinds[n] === 'sensory_relay' ? SENSES[+n.slice(2)] : b.kinds[n] === 'output_projection' ? `button ${n.slice(3)}` : n);
  const counts = {};
  for (const n of hidden) counts[g.nodes[n]] = (counts[g.nodes[n]] || 0) + 1;
  const effects = {};
  for (const e of b.edges) effects[e[2]] = (effects[e[2]] || 0) + 1;

  const el = h('div', { class: 'chart', style: { height: '660px' } });
  const changes = parentBrain ? (added.length + removed.length + addedNodes.length + removedNodes.length) : null;
  const graphCard = card(`${b.profile.id} · ${ARMS[arm]?.label || arm}`, `Recovered from: ${b.source}. Hover a neuron to isolate its connections.`,
    legend([...Object.entries(TYPE_LABEL).map(([k, l]) => ({ label: l, color: TYPE_COLOR[k], kind: 'dot' })),
      ...Object.entries(EFFECT_COLOR).map(([k, c]) => ({ label: `${k} edge`, color: c })),
      parentBrain && { label: 'Added vs parent', color: 'var(--series-8)' }].filter(Boolean)), el);
  setTimeout(() => chart(el, (t) => ({
    ...base(t),
    tooltip: { trigger: 'item', ...base(t).tooltip, formatter: (q) => {
      if (q.dataType === 'edge') { const e = q.data.raw; return tt(`${label(e[0])} → ${label(e[1])}`, [{ label: 'Effect', value: e[2] }, { label: 'Synaptic memory', value: e[3] ? 'yes (weight 0.5, trace)' : 'no (fixed weight 1.0)' }, q.data.added && { label: 'Change', value: 'added vs parent' }]); }
      const n = q.data.id;
      return tt(label(n), [{ label: 'Type', value: TYPE_LABEL[b.kinds[n]] || b.kinds[n] }, { label: 'Neuron ID', value: n }, { label: 'Edges in / out', value: `${b.edges.filter((e) => e[1] === n).length} / ${b.edges.filter((e) => e[0] === n).length}` }]);
    } },
    series: [{
      type: 'graph', layout: 'none', roam: true, draggable: true, left: 110, right: 90, top: 20, bottom: 20,
      edgeSymbol: ['none', 'arrow'], edgeSymbolSize: [0, 6], emphasis: { focus: 'adjacency', lineStyle: { width: 2.5 } },
      label: { show: true, color: t.text2, fontSize: 11, fontFamily: t.font },
      data: Object.keys(pos).map((n) => {
        const type = b.kinds[n];
        const isIn = type === 'sensory_relay', isOut = type === 'output_projection';
        const isNew = addedNodes.includes(n);
        return { id: n, name: n, x: pos[n][0], y: pos[n][1], symbolSize: isIn || isOut ? 12 : 9 + Math.min(10, (degree[n] || 0) * 0.8),
          itemStyle: { color: cssv(TYPE_COLOR[type]), opacity: isIn && !usedInputs.has(n) ? 0.25 : 1, borderColor: isNew ? t.series[7] : t.surface1, borderWidth: isNew ? 3 : 2 },
          label: { position: isIn ? 'left' : isOut ? 'right' : 'top', formatter: label(n), color: isIn && !usedInputs.has(n) ? t.text3 : t.text2 } };
      }),
      links: b.edges.map((e) => {
        const isAdded = parentEdges && !parentEdges.has(key(e));
        const back = pos[e[1]][0] <= pos[e[0]][0];
        return { source: e[0], target: e[1], raw: e, added: isAdded,
          lineStyle: { color: isAdded ? t.series[7] : cssv(EFFECT_COLOR[e[2]] || 'var(--neutral-mark)'), width: isAdded ? 2.6 : 1.1, opacity: isAdded ? 1 : 0.6, curveness: back ? 0.35 : 0.06 } };
      }),
    }],
  })));

  const side = [];
  side.push(card('Genes', null,
    h('div', { class: 'stats' },
      stat('Firing threshold', fmt.num(g.threshold, 3), g.threshold < 0.5 ? 'below one synapse (0.5): any single input fires' : 'needs more than one synapse or trace help'),
      stat('Motor cooldown', `${g.cooldown} ticks`, 'between presses'),
      stat('Hidden neurons', hidden.length, Object.entries(counts).map(([k, v]) => `${v} ${TYPE_LABEL[k].toLowerCase()}`).join(', ')),
      stat('Edges', b.edges.length, Object.entries(effects).map(([k, v]) => `${v} ${k}`).join(', '))),
    h('dl', { class: 'kv' },
      h('dt', {}, 'Senses wired'), h('dd', {}, [...usedInputs].map(label).join(', ') || 'none'),
      h('dt', {}, 'Senses ignored'), h('dd', {}, inputs.filter((n) => !usedInputs.has(n)).map(label).join(', ') || 'none'),
      h('dt', {}, 'Buttons driven'), h('dd', {}, outputs.filter((n) => b.edges.some((e) => e[1] === n)).map(label).join(', ') || 'none'),
      h('dt', {}, 'Rewiring rule'), h('dd', { class: 'mono' }, Object.entries(g.rule).map(([k, v]) => `${k} ${typeof v === 'number' && !Number.isInteger(v) ? v.toFixed(3) : v}`).join(' · ')),
      h('dt', {}, 'Teacher'), h('dd', { class: 'mono' }, b.profile.donor ? `${b.profile.donor.id}` : 'none'),
      h('dt', {}, 'Parent'), h('dd', { class: 'mono' }, b.profile.parent ? h('a', { href: link('circuits', { arm, id: b.profile.parent }) }, b.profile.parent) : 'founder')),
    h('div', { class: 'row', style: { marginTop: '12px' } },
      h('a', { class: 'button small', href: link('lab', { arm, id: b.profile.id, stage: 3, mode: 'remap', seed: 42 }) }, 'Run in room lab'),
      /^g\d{6}-\d{3}$/.test(b.profile.id) && h('a', { class: 'button small', href: link('lineage', { arm, id: b.profile.id }) }, 'Show lineage'))));
  if (parentBrain) {
    const pg = parentBrain.profile.genes;
    const rows = [
      ...addedNodes.map((n) => ({ change: 'neuron added', what: `${n} (${TYPE_LABEL[g.nodes[n]]})` })),
      ...removedNodes.map((n) => ({ change: 'neuron removed', what: `${n} (${TYPE_LABEL[pg.nodes[n]]})` })),
      ...added.map((e) => ({ change: 'edge added', what: `${label(e[0])} → ${label(e[1])} · ${e[2]}` })),
      ...removed.map((e) => ({ change: 'edge removed', what: `${label(e[0])} → ${label(e[1])} · ${e[2]}` })),
      ...(pg.threshold !== g.threshold ? [{ change: 'threshold', what: `${pg.threshold.toFixed(3)} → ${g.threshold.toFixed(3)}` }] : []),
      ...(pg.cooldown !== g.cooldown ? [{ change: 'cooldown', what: `${pg.cooldown} → ${g.cooldown}` }] : []),
      ...Object.keys(g.rule).filter((k) => pg.rule[k] !== g.rule[k]).map((k) => ({ change: `rule: ${k}`, what: `${fmtv(pg.rule[k])} → ${fmtv(g.rule[k])}` })),
    ];
    side.push(card(`Changes vs parent ${b.profile.parent}`, rows.length ? `${rows.length} differences. A copied elite has none.` : 'Identical genes: this controller is an unmutated copy of its parent.',
      rows.length ? dataTable([{ key: 'change', label: 'Change' }, { key: 'what', label: 'Detail' }], rows, { sortable: false, maxHeight: '320px' }) : null));
  }
  return [h('div', { class: 'split' }, graphCard, h('div', {}, side))];
}

const fmtv = (v) => (typeof v === 'number' && !Number.isInteger(v) ? v.toFixed(3) : String(v));
