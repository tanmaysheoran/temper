const runSelect = document.getElementById("runSelect");
const gateCards = document.getElementById("gateCards");
const rawJson = document.getElementById("rawJson");
const evoCanvas = document.getElementById("evoCanvas");

function drawEvolution(generations) {
  const ctx = evoCanvas.getContext("2d");
  const w = evoCanvas.width;
  const h = evoCanvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!generations || !generations.length) {
    ctx.fillStyle = "#8b949e";
    ctx.fillText("No generational ES records in this run.", 16, 32);
    return;
  }
  const bySeed = {};
  let maxGen = 1;
  let minF = Infinity;
  let maxF = -Infinity;
  for (const row of generations) {
    const s = String(row.seed_idx ?? 0);
    (bySeed[s] = bySeed[s] || []).push(row);
    maxGen = Math.max(maxGen, row.generation);
    const val = row.best_fitness ?? row.max_fitness ?? 0;
    minF = Math.min(minF, val);
    maxF = Math.max(maxF, val);
  }
  const span = Math.max(1e-6, maxF - minF);
  const colors = ["#58a6ff", "#3fb950", "#d29922", "#bc8cff"];
  Object.keys(bySeed).forEach((k, idx) => {
    const pts = bySeed[k].sort((a, b) => a.generation - b.generation);
    ctx.strokeStyle = colors[idx % colors.length];
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = 24 + (p.generation / maxGen) * (w - 48);
      const val = p.best_fitness ?? p.max_fitness ?? 0;
      const y = h - 22 - ((val - minF) / span) * (h - 44);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

async function loadSummary(runId) {
  const resp = await fetch(`/api/runs/${encodeURIComponent(runId)}/summary`);
  const data = await resp.json();
  gateCards.innerHTML = "";
  for (const [name, g] of Object.entries(data.gates || {})) {
    const card = document.createElement("div");
    card.className = "card";
    const ok = Boolean(g.passed);
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <strong>Gate ${g.gate ?? name}</strong>
        <span class="badge ${ok ? "ok" : "fail"}">${ok ? "PASSED" : "FAILED"}</span>
      </div>
      <div style="font-size:12px;color:#8b949e">Elapsed: ${(g.elapsed_s ?? 0).toFixed(2)}s</div>
    `;
    gateCards.appendChild(card);
  }
  rawJson.textContent = JSON.stringify(data.gates, null, 2);
  drawEvolution(data.generations);
}

async function init() {
  const resp = await fetch("/api/runs");
  const { runs } = await resp.json();
  runSelect.innerHTML = "";
  for (const r of runs) {
    const opt = document.createElement("option");
    opt.value = r.id;
    opt.textContent = r.id;
    runSelect.appendChild(opt);
  }
  if (runs.length) {
    await loadSummary(runs[0].id);
  }
  runSelect.addEventListener("change", () => loadSummary(runSelect.value));
}

init();
