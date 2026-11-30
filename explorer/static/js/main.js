import { disposeCharts, errorBox, h, rerenderCharts } from './core.js';

const views = {
  findings: () => import('./findings.js'),
  evolution: () => import('./evolution.js'),
  heldout: () => import('./heldout.js'),
  endurance: () => import('./endurance.js'),
  lineage: () => import('./lineage.js'),
  circuits: () => import('./circuits.js'),
  lab: () => import('./lab.js'),
  regression: () => import('./regression.js'),
  data: () => import('./data.js'),
};

const view = document.getElementById('view');
let token = 0;

async function route() {
  const [path] = location.hash.replace(/^#\/?/, '').split('?');
  const tab = views[path] ? path : 'findings';
  for (const a of document.querySelectorAll('#tabs a')) {
    if (a.dataset.tab === tab) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
  const mine = ++token;
  disposeCharts();
  view.replaceChildren(h('p', { class: 'loading' }, 'Loading…'));
  try {
    const mod = await views[tab]();
    if (mine !== token) return;
    const root = h('div');
    view.replaceChildren(root);
    await mod.render(root, () => mine === token);
  } catch (err) {
    console.error(err);
    if (mine === token) view.replaceChildren(errorBox(err));
  }
  if (mine === token && !location.hash.includes('?')) window.scrollTo({ top: 0 });
}

window.addEventListener('hashchange', route);
route();

// Theme: system → light → dark.
const themeButton = document.getElementById('theme');
const order = ['', 'light', 'dark'];
function showTheme() {
  const t = document.documentElement.dataset.theme || '';
  themeButton.textContent = 'Theme: ' + (t || 'system');
}
themeButton.addEventListener('click', () => {
  const cur = document.documentElement.dataset.theme || '';
  const next = order[(order.indexOf(cur) + 1) % order.length];
  if (next) document.documentElement.dataset.theme = next; else delete document.documentElement.dataset.theme;
  try { if (next) localStorage.setItem('temper-theme', next); else localStorage.removeItem('temper-theme'); } catch (e) { /* storage unavailable */ }
  showTheme();
  rerenderCharts();
});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => rerenderCharts());
showTheme();
