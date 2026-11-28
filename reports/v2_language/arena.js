(() => {
  const byId = id => document.getElementById(id);
  const percent = value => value == null ? "—" : (100 * value).toFixed(1) + "%";
  const text = (tag, value) => {
    const node = document.createElement(tag);
    node.textContent = value;
    return node;
  };
  function link(label, path) {
    const node = text("a", label);
    node.href = path;
    return node;
  }
  async function json(url, options) {
    const response = await fetch(url, {cache: "no-store", ...options});
    if (!response.ok) throw new Error("Request failed (" + response.status + ")");
    return response.json();
  }
  function row(values) {
    const tr = document.createElement("tr");
    for (const value of values) {
      const cell = tr.insertCell();
      cell.append(value);
    }
    return tr;
  }
  function showBrain(brain) {
    const latest = brain.baby_trajectory.at(-1);
    const phase = brain.phase === "alphabet" ? "Alphabet cycles" : "Word turns";
    const count = brain.indicators;
    return row([
      brain.title, phase + " · " + brain.step.toLocaleString() + " / " + brain.total_steps.toLocaleString(),
      percent(brain.final_exact_rate ?? latest?.exact_rate), String(count.da_positive_bursts),
      String(count.da_negative_bursts), percent(brain.alpha_retention_top1 ?? brain.alpha_unseen_top1),
      brain.live_audio ? link("Listen", brain.live_audio + "?step=" + brain.step) : "—"
    ]);
  }
  async function history() {
    const entries = await json("experiment_log.json");
    byId("arena-history").replaceChildren(...entries.map(entry => row([
      link(entry.label, entry.report_url), entry.scale, entry.baby_prompted_sim.toFixed(3),
      percent(entry.alpha_retention_top1), entry.audio_url ? link("Listen", entry.audio_url) : "—"
    ])));
  }

  let ready = false;
  let sending = false;
  let historyVersion;
  async function refresh() {
    try {
      // Read the runner's atomic snapshots directly so the archive also works on a static server.
      const meta = await json("arena/arena_meta.json");
      const brains = await Promise.all(meta.brain_ids.map(id => json("arena/live_" + id + ".json").catch(() => null)));
      byId("arena-rows").replaceChildren(...brains.filter(b => b && b.run_id === meta.run_id).map(showBrain));
      byId("arena-status").textContent = meta.status + " · " + meta.run_id;
      const voice = meta.voice;
      byId("arena-voice").textContent = "Each brain controls the pitch and formants of a synthesizer calibrated to Sara’s recording. The measured median pitch is "
        + voice.f0_median_hz + " Hz, with a working range of " + voice.f0_low_hz + "–" + voice.f0_high_hz + " Hz.";
      byId("arena-assets").hidden = meta.status !== "complete";
      const version = meta.run_id + "/" + meta.status;
      if (historyVersion !== version) {
        await history();
        historyVersion = version;
      }
      const api = meta.status === "complete" ? await json("/api/arena/live").catch(() => null) : null;
      ready = Boolean(api && api.meta.run_id === meta.run_id && api.loaded_checkpoints.length === meta.brain_ids.length);
      if (!sending && !byId("arena-replies").childElementCount) {
        byId("arena-talk-status").textContent = ready ? "All three trained checkpoints are ready."
          : meta.status === "complete" ? "Interactive replies require the updated language server." : "Replies open when training finishes.";
      }
    } catch {
      ready = false;
      byId("arena-status").textContent = "Waiting for arena data…";
    } finally {
      byId("arena-submit").disabled = !ready || sending;
      window.setTimeout(refresh, ready ? 30000 : 5000);
    }
  }

  byId("arena-form").addEventListener("submit", async event => {
    event.preventDefault();
    const prompt = byId("arena-prompt").value.trim();
    if (!prompt || !ready || sending) return;
    sending = true;
    byId("arena-submit").disabled = true;
    byId("arena-talk-status").textContent = "Generating three replies…";
    byId("arena-replies").replaceChildren();
    try {
      const result = await json("/api/arena/talk_all", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text: prompt, learn: false})
      });
      if (result.error) throw new Error(result.error);
      for (const reply of Object.values(result.replies)) {
        const card = document.createElement("div");
        card.className = "card";
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "none";
        audio.src = reply.audio_dialogue;
        audio.setAttribute("aria-label", reply.title + " dialogue");
        card.append(text("strong", reply.title), text("p", reply.pronunciation || "Silent"),
          text("p", "Closest word · " + (reply.closest_word || "—") + " (" + reply.word_similarity.toFixed(3) + ")"), audio);
        byId("arena-replies").append(card);
      }
      byId("arena-talk-status").textContent = result.persona + " said “" + result.caregiver + "”. Each clip pairs the prompt with one reply.";
    } catch (error) {
      byId("arena-talk-status").textContent = error.message;
    } finally {
      sending = false;
      byId("arena-submit").disabled = !ready;
    }
  });
  refresh();
})();
