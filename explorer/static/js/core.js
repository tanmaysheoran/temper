// Shared helpers: data access, theming, charts, tables, routing.

export const ARMS = {
  fixed: { label: 'Fixed wiring', short: 'Fixed', slot: 1, run: 'v3-fixed-wiring-eight-hour' },
  plastic: { label: 'Live rewiring', short: 'Rewiring', slot: 2, run: 'v3-eight-hour' },
  alpha: { label: 'Rewiring · branch α', short: 'Branch α', slot: 3, run: 'v3-eight-hour/branches/alpha' },
  beta: { label: 'Rewiring · branch β', short: 'Branch β', slot: 4, run: 'v3-eight-hour/branches/beta' },
};
export const SENSES = ['cold', 'comfortable', 'hot', 'warming', 'cooling', 'distress', 'relief', 'airflow', 'light', 'power', 'click0', 'click1', 'click2', 'click3', 'click4'];
export const DEVICES = ['ac', 'heater', 'light', 'power', 'vent'];
export const DEATHS = ['survived', 'cumulative injury', 'lethal cold', 'lethal heat'];
export const CONDITIONS = {
  intact: 'Intact',
  no_short_term: 'No short-term trace',
  no_fast_drive: 'No fast drive (trace kept)',
  no_consolidation: 'No consolidation',
  no_rewiring: 'No live rewiring',
  no_sharing: 'No rule sharing',
};
export const MECHANISM = {
  no_short_term: 'Short-term trace',
  no_fast_drive: 'Fast trace drive',
  no_consolidation: 'Consolidation',
  no_rewiring: 'Live rewiring',
  no_sharing: 'Rule sharing',
};

// ── DOM ────────────────────────────────────────────────────────────────
export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
export const $ = (sel, root = document) => root.querySelector(sel);
export function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
export function card(title, desc, ...kids) {
  return h('section', { class: 'card' }, title && h('h2', {}, title), desc && h('p', { class: 'desc' }, desc), ...kids);
}
export function stat(label, value, sub, cls = '') {
  return h('div', { class: 'stat ' + cls }, h('div', { class: 'label' }, label), h('div', { class: 'value' }, value), sub && h('div', { class: 'sub' }, sub));
}
export function field(label, control) {
  return h('label', { class: 'field' }, label, control);
}
export function select(options, value, onchange) {
  const el = h('select', { onchange: (e) => onchange(e.target.value) });
  for (const o of options) {
    const [v, label] = Array.isArray(o) ? o : [o, o];
    if (Array.isArray(label)) { // optgroup
      const g = h('optgroup', { label: v });
      for (const [vv, ll] of label) g.append(h('option', { value: vv, selected: String(vv) === String(value) }, ll));
      el.append(g);
    } else el.append(h('option', { value: v, selected: String(v) === String(value) }, label));
  }
  return el;
}
export function seg(options, value, onchange) {
  const wrap = h('div', { class: 'seg', role: 'group' });
  for (const [v, label] of options) {
    const b = h('button', { type: 'button', 'aria-pressed': String(v) === String(value) ? 'true' : 'false' }, label);
    b.addEventListener('click', () => {
      for (const x of wrap.children) x.setAttribute('aria-pressed', 'false');
      b.setAttribute('aria-pressed', 'true');
      onchange(v);
    });
    wrap.append(b);
  }
  return wrap;
}
export function badge(text, kind = '') {
  const ico = kind === 'good' ? '✓' : kind === 'bad' ? '✕' : null;
  return h('span', { class: 'badge ' + kind }, ico && h('span', { class: 'ico', 'aria-hidden': 'true' }, ico), text);
}
export function armPill(arm) {
  return h('span', { class: 'pill-arm' }, h('i', { style: { background: armColor(arm) } }), ARMS[arm]?.label ?? arm);
}
export function errorBox(err) {
  return h('div', { class: 'err' }, String(err?.message || err));
}

// ── formatting ─────────────────────────────────────────────────────────
export const fmt = {
  pct: (v, d = 1) => (v == null || Number.isNaN(v) ? '—' : (v * 100).toFixed(d) + '%'),
  num: (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d })),
  int: (v) => (v == null ? '—' : Math.round(v).toLocaleString('en-US')),
  pp: (v, d = 2) => (v == null ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(v).toFixed(d) + ' pp'),
  compact: (v) => {
    if (v == null) return '—';
    const a = Math.abs(v);
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1).replace(/\.0$/, '') + 'M';
    if (a >= 1e4) return (v / 1e3).toFixed(0) + 'K';
    return Math.round(v).toLocaleString('en-US');
  },
  hours: (s) => (s / 3600).toFixed(2) + ' h',
};
export function axisNum(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toLocaleString('en-US') + 'M';
  if (a >= 1e4) return (v / 1e3).toLocaleString('en-US') + 'K';
  return v.toLocaleString('en-US');
}

// ── data ───────────────────────────────────────────────────────────────
const cache = new Map();
export const api = {
  get(path) {
    if (!cache.has(path)) {
      cache.set(path, fetch(path).then(async (r) => {
        const body = await r.json().catch(() => ({}));
        if (!r.ok) { cache.delete(path); throw new Error(body.error || `${r.status} ${r.statusText}`); }
        return body;
      }));
    }
    return cache.get(path);
  },
  async fresh(path) {
    const r = await fetch(path);
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
    return body;
  },
  async post(path, data) {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.error || `${r.status} ${r.statusText}`);
    return body;
  },
};

// ── statistics ─────────────────────────────────────────────────────────
export function smooth(values, window) {
  if (!window || window <= 1) return values;
  const half = Math.floor(window / 2);
  const out = new Array(values.length);
  let sum = 0, count = 0, lo = 0, hi = -1;
  for (let i = 0; i < values.length; i++) {
    const a = Math.max(0, i - half), b = Math.min(values.length - 1, i + half);
    while (hi < b) { hi++; if (values[hi] != null) { sum += values[hi]; count++; } }
    while (lo < a) { if (values[lo] != null) { sum -= values[lo]; count--; } lo++; }
    out[i] = count ? sum / count : null;
  }
  return out;
}
export function wilson(k, n, z = 1.96) {
  if (!n) return [null, null];
  const p = k / n, d = 1 + z * z / n;
  const c = (p + z * z / (2 * n)) / d;
  const m = (z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d;
  return [Math.max(0, c - m), Math.min(1, c + m)];
}
export function mean(a) { let s = 0, n = 0; for (const v of a) if (v != null) { s += v; n++; } return n ? s / n : null; }
export function median(a) { const s = a.filter((v) => v != null).sort((x, y) => x - y); if (!s.length) return null; const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }
export function binomTail(k, n) { // two-sided exact binomial p for McNemar (p=0.5)
  if (n === 0) return 1;
  const lgam = (x) => { let s = 0; for (let i = 2; i <= x; i++) s += Math.log(i); return s; };
  const lf = [0]; for (let i = 1; i <= n; i++) lf[i] = lf[i - 1] + Math.log(i);
  const pmf = (i) => Math.exp(lf[n] - lf[i] - lf[n - i] - n * Math.LN2);
  const lo = Math.min(k, n - k);
  let p = 0; for (let i = 0; i <= lo; i++) p += pmf(i);
  return Math.min(1, 2 * p);
}

// ── theme ──────────────────────────────────────────────────────────────
export function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
export function armColor(arm) {
  if (!ARMS[arm]) return css('--neutral-mark');
  return css(`--series-${ARMS[arm].slot}`);
}
export function theme() {
  const t = {};
  for (const k of ['surface-1', 'surface-2', 'text-1', 'text-2', 'text-3', 'grid', 'axis', 'border', 'border-strong', 'neutral-mark', 'neutral-strong',
    'band-comfort', 'band-safe', 'good', 'critical', 'warning', 'div-neg', 'div-mid', 'div-pos', 'link']) t[k.replace(/-(\w)/g, (_, c) => c.toUpperCase())] = css('--' + k);
  t.series = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css('--series-' + i));
  t.seq = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => css('--seq-' + i));
  t.font = css('--font');
  t.dark = (document.documentElement.dataset.theme === 'dark') || (!document.documentElement.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches);
  return t;
}

// ── charts ─────────────────────────────────────────────────────────────
const mounted = new Set();
export function chart(el, build, { group } = {}) {
  if (!el.isConnected) return { render() {}, inst: { on() {}, getOption: () => ({}), isDisposed: () => true }, stub: true };
  const inst = echarts.init(el, null, { renderer: 'canvas' });
  const rec = { el, inst, build };
  rec.render = (b) => { if (b) rec.build = b; inst.setOption(rec.build(theme()), true); };
  rec.render();
  const ro = new ResizeObserver(() => inst.resize());
  ro.observe(el);
  rec.ro = ro;
  if (group) { inst.group = group; echarts.connect(group); }
  mounted.add(rec);
  return rec;
}
export function disposeCharts() {
  for (const r of mounted) { r.ro.disconnect(); r.inst.dispose(); }
  mounted.clear();
}
export function rerenderCharts() { for (const r of mounted) if (!r.inst.isDisposed()) r.render(); }

export function base(t, extra = {}) {
  return {
    animation: false,
    textStyle: { fontFamily: t.font, color: t.text2, fontSize: 12 },
    grid: { left: 56, right: 22, top: 18, bottom: 36, ...(extra.grid || {}) },
    tooltip: {
      trigger: 'axis', confine: true, backgroundColor: t.surface1, borderColor: t.borderStrong, borderWidth: 1,
      padding: [8, 10], textStyle: { color: t.text1, fontSize: 12 },
      extraCssText: 'box-shadow:0 6px 24px rgba(0,0,0,.14);border-radius:8px;',
      axisPointer: { type: 'line', lineStyle: { color: t.axis, width: 1 }, label: { show: false } },
      ...(extra.tooltip || {}),
    },
  };
}
export function xValue(t, o = {}) {
  const { axisLabel, ...rest } = o;
  return { type: 'value', axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }, splitLine: { show: false },
    axisLabel: { color: t.text2, hideOverlap: true, formatter: axisNum, ...(axisLabel || {}) }, nameLocation: 'middle', nameGap: 24, nameTextStyle: { color: t.text2 }, ...rest };
}
export function yValue(t, o = {}) {
  const { axisLabel, ...rest } = o;
  return { type: 'value', splitLine: { lineStyle: { color: t.grid } }, axisLine: { show: false }, axisTick: { show: false },
    axisLabel: { color: t.text2, hideOverlap: true, formatter: axisNum, ...(axisLabel || {}) }, nameTextStyle: { color: t.text2, align: 'left', padding: [0, 0, 0, -40] }, ...rest };
}
export function xCategory(t, data, o = {}) {
  return { type: 'category', data, axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false },
    axisLabel: { color: t.text2, hideOverlap: true }, ...o };
}
export function line(name, data, color, o = {}) {
  return { type: 'line', name, data, showSymbol: false, symbolSize: 8, lineStyle: { width: 2, color, cap: 'round', join: 'round' }, itemStyle: { color }, emphasis: { disabled: true }, ...o };
}
export function zoom(t, o = {}) {
  return [
    { type: 'inside', xAxisIndex: o.xAxisIndex ?? 0, filterMode: 'none' },
    { type: 'slider', xAxisIndex: o.xAxisIndex ?? 0, height: 18, bottom: 4, filterMode: 'none', borderColor: t.border,
      backgroundColor: 'transparent', fillerColor: t.dark ? 'rgba(255,255,255,0.06)' : 'rgba(0,0,0,0.05)',
      dataBackground: { lineStyle: { color: t.axis }, areaStyle: { color: t.grid } },
      selectedDataBackground: { lineStyle: { color: t.text3 }, areaStyle: { color: t.grid } },
      handleStyle: { color: t.surface1, borderColor: t.text3 }, moveHandleStyle: { color: t.axis },
      textStyle: { color: t.text2, fontSize: 11 }, labelFormatter: (v) => axisNum(Math.round(v)), ...(o.slider || {}) },
  ];
}
export function tt(header, rows) {
  const r = rows.filter(Boolean).map((x) => `<div class="tt-r"><span>${x.color ? `<i class="${x.kind === 'dot' ? 'd' : 'k'}" style="background:${x.color}"></i>` : ''}${esc(x.label)}</span><b>${esc(x.value)}</b></div>`).join('');
  return `<div class="tt">${header != null ? `<div class="tt-h">${esc(header)}</div>` : ''}${r}</div>`;
}
export function legend(items) {
  return h('div', { class: 'legend' }, items.map((it) => h('span', {}, h('i', { class: it.kind || 'key', style: { background: it.color, ...(it.kind === 'band' ? { border: `1px solid ${it.border || 'transparent'}` } : {}) } }), it.label)));
}

// ── tables ─────────────────────────────────────────────────────────────
export function dataTable(columns, rows, opts = {}) {
  let sortKey = opts.sortKey, dir = opts.dir || -1;
  const wrap = h('div', { class: 'table-wrap', style: opts.maxHeight ? { maxHeight: opts.maxHeight } : {} });
  const draw = () => {
    let data = rows.slice();
    if (sortKey != null) {
      const col = columns.find((c) => c.key === sortKey);
      const val = col?.sort || ((r) => r[sortKey]);
      data.sort((a, b) => { const x = val(a), y = val(b); if (x == null) return 1; if (y == null) return -1; return (x < y ? -1 : x > y ? 1 : 0) * dir; });
    }
    const thead = h('thead', {}, h('tr', {}, columns.map((c) => {
      const th = h('th', { class: (c.num ? 'num ' : '') + (opts.sortable === false ? '' : 'sortable'), title: c.title || null }, c.label + (sortKey === c.key ? (dir > 0 ? ' ↑' : ' ↓') : ''));
      if (opts.sortable !== false) th.addEventListener('click', () => { if (sortKey === c.key) dir = -dir; else { sortKey = c.key; dir = c.num ? -1 : 1; } draw(); });
      return th;
    })));
    const tbody = h('tbody');
    for (const r of data) {
      const tr = h('tr', { class: (opts.onRow ? 'clickable ' : '') + (opts.selected && opts.selected(r) ? 'selected' : '') });
      for (const c of columns) {
        const v = c.render ? c.render(r) : (c.fmt ? c.fmt(r[c.key], r) : r[c.key]);
        tr.append(h('td', { class: c.num ? 'num' : '' }, v instanceof Node ? v : (v ?? '—')));
      }
      if (opts.onRow) tr.addEventListener('click', () => opts.onRow(r));
      tbody.append(tr);
    }
    wrap.replaceChildren(h('table', { class: 'data' }, thead, tbody));
  };
  draw();
  wrap.redraw = (newRows) => { if (newRows) rows = newRows; draw(); };
  return wrap;
}
export function downloadCSV(name, columns, rows) {
  const q = (v) => { const s = v == null ? '' : String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  const text = [columns.map((c) => q(c.label ?? c.key)).join(','), ...rows.map((r) => columns.map((c) => q(c.csv ? c.csv(r) : r[c.key])).join(','))].join('\n');
  const a = h('a', { href: URL.createObjectURL(new Blob([text], { type: 'text/csv' })), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
export function tableToggle(makeTable, label = 'Show data table') {
  const d = h('details', { class: 'more' }, h('summary', {}, label));
  let built = false;
  d.addEventListener('toggle', () => { if (d.open && !built) { d.append(makeTable()); built = true; } });
  return d;
}

// ── routing ────────────────────────────────────────────────────────────
export function params() {
  const [, query = ''] = location.hash.split('?');
  return new URLSearchParams(query);
}
export function setParams(obj) {
  const [path] = location.hash.split('?');
  const p = params();
  for (const [k, v] of Object.entries(obj)) { if (v == null || v === '') p.delete(k); else p.set(k, v); }
  const q = p.toString();
  history.replaceState(null, '', (path || '#/findings') + (q ? '?' + q : ''));
}
export function link(tab, obj = {}) {
  const q = new URLSearchParams(Object.entries(obj).filter(([, v]) => v != null && v !== '')).toString();
  return `#/${tab}${q ? '?' + q : ''}`;
}
export function go(tab, obj) { location.hash = link(tab, obj); }

export function pageHead(title, text) {
  return h('div', { class: 'page-head' }, h('h1', {}, title), text && h('p', {}, text));
}
