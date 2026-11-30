"""Export the trained V1, V2 and V2-acoustic brains as compact JSON for the lackofabetter.work brain maps.

Each export holds the real neuron populations, the strongest synapses (sampled per region pair so every
pathway stays visible), and a short spike recording from one genuine run of the trained network:

  v1        V1 champion g0006_i030 (study-4a8c…, gen 6 checkpoint) over one 96-tick room.
  v2        V2 champion s4_g00081_i042 (v2-overnight-e04ca71d440a, seed 4 gen 81) over one 96-tick room.
  acoustic  Brain C (dual DA+/DA- feedback, arena checkpoint) hearing an unfamiliar voice say a word and replying.

Usage: .venv/bin/python scripts/export_brain_maps.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ng.model import Hybrid, Room  # noqa: E402
from ng.neural import Circuit  # noqa: E402
from ng.v2.dynamics import SpikingPopulation  # noqa: E402
from ng.v2.envs import ProceduralRoom  # noqa: E402
from ng.v2.organism import NeuralOrganismV2  # noqa: E402

V1_RUN = ROOT / "runs/study-4a8c692e2fcc4b15bffcb2d2f4025fb3"
V2_RUN = ROOT / "runs/v2-overnight-e04ca71d440a"
ACOUSTIC_CKPT = ROOT / "checkpoints/language/arena/brain_c_dual_feedback.npz"
ROOM_SEED = 9017  # one fresh room for every replay
TICKS = 96


def r3(x):
    return float(round(float(x), 3))


def sample_edges(pre, post, weight, region_of, budget, floor=18, cap=240):
    """Keep the strongest synapses, sharing the budget across region pairs so small pathways still show."""
    pre, post, weight = (np.asarray(v) for v in (pre, post, weight))
    groups = defaultdict(list)
    for i in range(len(pre)):
        groups[(int(region_of[pre[i]]), int(region_of[post[i]]))].append(i)
    total = len(pre)
    keep = []
    for key, idx in groups.items():
        idx = np.array(idx)
        share = min(cap, max(floor, int(round(budget * len(idx) / max(1, total)))))
        order = idx[np.argsort(-np.abs(weight[idx]))][:share]
        keep.extend(order.tolist())
    keep = np.array(sorted(keep), dtype=int)
    return [[int(pre[i]), int(post[i]), r3(weight[i])] for i in keep]


def pair_counts(pre, post, region_of):
    counts = defaultdict(int)
    for a, b in zip(pre, post):
        counts[(int(region_of[a]), int(region_of[b]))] += 1
    return counts


def matrix_edges(W, pre_offset, post_offset, mask=None, thresh=1e-8):
    W = np.asarray(W)
    sel = np.abs(W) > thresh
    if mask is not None:
        sel &= np.asarray(mask, bool)
    r, c = np.nonzero(sel)
    return r + pre_offset, c + post_offset, W[r, c]


def pack_frames(frames):
    """frames: list of dict[region_key -> list[int]] → list of flat id lists."""
    return [sorted(set(f)) for f in frames]


class Recorder:
    """Records spikes from every SpikingPopulation.step call, grouped into synchronous frames."""

    def __init__(self, pops: dict[str, tuple[SpikingPopulation, int]]):
        self.pops = {id(p): (name, off) for name, (p, off) in pops.items()}
        self.frames: list[list[int]] = []
        self.current: dict[str, list[int]] = {}
        self.marks: list[tuple[int, str]] = []
        self._orig = SpikingPopulation.step
        rec = self

        def step(pop, *args, **kwargs):
            out = rec._orig(pop, *args, **kwargs)
            hit = rec.pops.get(id(pop))
            if hit is not None:
                name, off = hit
                if name in rec.current:
                    rec.flush()
                rec.current[name] = (np.flatnonzero(pop.spikes) + off).tolist()
            return out

        SpikingPopulation.step = step

    def flush(self):
        if self.current:
            ids = [i for v in self.current.values() for i in v]
            self.frames.append(sorted(ids))
            self.current = {}

    def mark(self, label):
        self.flush()
        self.marks.append((len(self.frames), label))

    def close(self):
        self.flush()
        SpikingPopulation.step = self._orig


# ── V1 ────────────────────────────────────────────────────────────────────────

def export_v1():
    meta = json.loads((V1_RUN / "checkpoints/gen_0006.json").read_text())
    genome = meta["best_genome"]
    ckpt = np.load(V1_RUN / "checkpoints/gen_0006_best.npz", allow_pickle=False)
    data = {k: ckpt[k] for k in ckpt.files}
    agent = Hybrid(genome, seed=ROOM_SEED, n_actions=5)
    agent.circuit.restore({k[2:]: v for k, v in data.items() if k.startswith("c_")})
    agent.memory.restore({k[2:]: v for k, v in data.items() if k.startswith("m_")})
    for k in ("q", "parity", "motor"):
        setattr(agent, k, data[k].copy())
    agent.reset_episode()

    circ = agent.circuit
    sizes = [int(genome["sensory"]), int(genome["recurrent"]), int(genome["value"]), int(genome["motor"])]
    n_spk = sum(sizes)
    cap = int(genome["memory_capacity"])
    region_of = np.r_[circ.module.astype(int), np.full(cap, 4)]

    frames, memory_frames, actions, temps = [], [], [], []
    orig = Circuit.tick

    def step(self, *a, **kw):
        out = orig(self, *a, **kw)
        if self is circ:
            frames.append(np.flatnonzero(self.spikes).tolist())
        return out

    Circuit.tick = step
    room = Room(ROOM_SEED)
    tick_index = []
    try:
        for t in range(TICKS):
            obs = room.obs.copy()
            a = int(agent.choose(obs))
            after, r = room.step(a)
            agent.observe(obs, a, after, r)
            # Cue-gated memory assembly for the pressed button (row 0) and the power context (row 1).
            # The cue-gated assembly that this tick's memory write used: (power state, executed action).
            mem = set((agent.memory.assemblies[int(obs[3] >= .5), a] + n_spk).tolist())
            tick_index.append(len(frames))
            memory_frames.append(sorted(int(i) for i in mem))
            actions.append(a)
            temps.append(r3(after[0]))
    finally:
        Circuit.tick = orig


    pre, post, w = circ.pre, circ.post, circ.weight
    edges = sample_edges(pre, post, w, region_of, budget=900)
    counts = pair_counts(pre, post, region_of)
    regions = [
        dict(key="sensory", label="Sensory", kind="spiking", n=sizes[0],
             note="Thermal receptive fields + device/button channels"),
        dict(key="recurrent", label="Recurrent", kind="spiking", n=sizes[1],
             note="Delayed LIF reservoir with sparse recurrence"),
        dict(key="value", label="Value", kind="spiking", n=sizes[2],
             note="Homeostatic drive read-out"),
        dict(key="motor", label="Motor", kind="spiking", n=sizes[3],
             note="Filtered spike rate per button"),
        dict(key="memory", label="Associative memory", kind="memory", n=cap,
             note="Cue-gated fast/slow synaptic memory (not spiking)"),
    ]
    links = [dict(source=regions[a]["key"], target=regions[b]["key"], synapses=int(c))
             for (a, b), c in sorted(counts.items())]
    links += [
        dict(source="sensory", target="memory", synapses=None, label="cue-gated assemblies"),
        dict(source="memory", target="motor", synapses=None, label="external action evaluator", external=True),
    ]
    return dict(
        id="v1",
        title="V1 champion g0006_i030",
        source="study-4a8c692e2fcc4b15bffcb2d2f4025fb3 · generation 6 checkpoint · one 96-tick room",
        regions=regions,
        region_of=region_of.tolist(),
        excitatory=np.r_[circ.excitatory.astype(int), np.ones(cap, int)].tolist(),
        edges=edges,
        links=links,
        frames=frames,
        tick_end=tick_index,
        tick_active=memory_frames,
        ticks=dict(action=actions, temperature=temps),
        totals=dict(spiking=n_spk, memory=cap, synapses=int(len(pre)), units=n_spk + cap),
    )


# ── V2 ────────────────────────────────────────────────────────────────────────

V2_REGION_SPECS = [
    ("sensory", "Sensory", "spiking", "Population-coded temperature, trend, devices, power"),
    ("wm", "Working memory", "spiking", "AdEx E/I pool with bistable toggle microcircuits"),
    ("motor", "Motor WTA", "spiking", "Winner-take-all spiking action selection"),
    ("fast", "Fast episodic", "memory", "One-shot spike-binding associations"),
    ("slow", "Slow semantic", "memory", "Replay-consolidated evidence"),
    ("pred", "Predictive", "continuous", "Forecasts the outcome of each action"),
    ("value", "Value / drives", "continuous", "Homeostatic error and intrinsic reward"),
    ("mod", "Neuromodulators", "continuous", "Dopamine and noradrenaline levels (two units)"),
]


def v2_layout(agent):
    sizes = [agent.sensory.n, agent.wm.n, agent.motor.n, agent.memory.W_fast.shape[0],
             agent.memory.W_slow.shape[0], agent.pred_activity.shape[0], agent.value_activity.shape[0],
             int(agent.g["n_mod"])]
    offsets = np.r_[0, np.cumsum(sizes)[:-1]].astype(int)
    region_of = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])
    return sizes, offsets, region_of


def v2_static_edges(agent, offsets, budget, extra_edges=()):
    det = agent.detail()
    pre, post, w = [det["pre"]], [det["post"]], [det["weight"]]
    # Sensory + WM → Motor projection.
    r, c, v = matrix_edges(agent.W_sm, 0, offsets[2], mask=agent.W_sm_mask)
    pre.append(r), post.append(c), w.append(v)
    # Sensory → fast / slow memory projections.
    for key, region in (("proj_fast", 3), ("proj_slow", 4)):
        M = getattr(agent.memory, key, None)
        if M is not None:
            r, c, v = matrix_edges(M, 0, offsets[region])
            pre.append(r), post.append(c), w.append(v)
    for e in extra_edges:
        pre.append(e[0]), post.append(e[1]), w.append(e[2])
    pre, post, w = (np.concatenate(x) for x in (pre, post, w))
    return pre, post, w


def continuous_frame(agent, offsets, thresh=0.7):
    """Mark non-spiking units whose normalised activity is high this tick."""
    det = agent.detail()
    out = []
    for region, key in ((3, "fast_act"), (4, "slow_act"), (5, "pred_activity"), (6, "value_activity")):
        a = np.abs(np.asarray(det[key], float)).ravel()
        if a.size and a.max() > 1e-9:
            a = a / a.max()
            out.extend((np.flatnonzero(a >= thresh) + offsets[region]).tolist())
    # The organism resizes [DA, NE, ACh, 5-HT] onto its n_mod units, so with two units: DA, NE.
    mod = np.asarray(agent.mod_activity, float)
    out.extend(int(offsets[7] + j) for j in np.flatnonzero(mod > 0.15))
    return out


def export_v2():
    champ = json.loads((ROOT / "reports/v2/best_architectures.json").read_text())["overall_champion"]
    genome = dict(champ["genome"])
    room = ProceduralRoom(ROOM_SEED, {})
    agent = NeuralOrganismV2(genome, ROOM_SEED, n_actions=room.n_actions)
    ck = np.load(V2_RUN / "checkpoints/seed_4/gen_00081_best.npz", allow_pickle=False)
    agent.restore({k: ck[k] for k in ck.files})
    agent.reset_episode()
    sizes, offsets, region_of = v2_layout(agent)

    rec = Recorder({"sensory": (agent.sensory, offsets[0]), "wm": (agent.wm, offsets[1]),
                    "motor": (agent.motor, offsets[2])})
    tick_end, tick_active, actions, temps = [], [], [], []
    try:
        for t in range(TICKS):
            obs = room.obs
            a = int(agent.choose(obs))
            after, r = room.step(a)
            agent.observe(obs, a, after, r)
            rec.flush()
            tick_active.append(continuous_frame(agent, offsets))
            tick_end.append(len(rec.frames))
            actions.append(a)
            temps.append(r3(after["state"][0]))
    finally:
        rec.close()

    pre, post, w = v2_static_edges(agent, offsets, 1400)
    edges = sample_edges(pre, post, w, region_of, budget=1400)
    counts = pair_counts(pre, post, region_of)
    regions = [dict(key=k, label=l, kind=kind, n=int(n), note=note)
               for (k, l, kind, note), n in zip(V2_REGION_SPECS, sizes)]
    links = [dict(source=regions[a]["key"], target=regions[b]["key"], synapses=int(c))
             for (a, b), c in sorted(counts.items())]
    links += [
        dict(source="fast", target="pred", synapses=None, label="recalled outcomes"),
        dict(source="slow", target="pred", synapses=None, label="consolidated outcomes"),
        dict(source="pred", target="motor", synapses=None, label="predicted ΔT drive"),
        dict(source="value", target="motor", synapses=None, label="homeostatic drive"),
        dict(source="mod", target="wm", synapses=None, label="gain / plasticity"),
    ]
    stats = agent.resource_stats()
    excit = np.r_[agent.sensory.excitatory, agent.wm.excitatory, agent.motor.excitatory,
                  np.ones(int(sum(sizes[3:])), bool)].astype(int)
    return dict(
        id="v2",
        title="V2 champion s4_g00081_i042",
        source="v2-overnight-e04ca71d440a · seed 4, generation 81 checkpoint · one 96-tick room",
        regions=regions,
        region_of=region_of.tolist(),
        excitatory=excit.tolist(),
        edges=edges,
        links=links,
        frames=rec.frames,
        tick_end=tick_end,
        tick_active=tick_active,
        ticks=dict(action=actions, temperature=temps),
        totals=dict(units=int(sum(sizes)), spiking=int(sum(sizes[:3])),
                    synapses=int(stats.get("spiking_synapses", len(pre)))),
    )


# ── V2 acoustic ───────────────────────────────────────────────────────────────

def export_acoustic(prompts=("mama", "no", "yes")):
    from ng.v2.acoustics import COCHLEA_BANDS, sample_speaker
    from ng.v2.language_harness import LanguageHarness

    h = LanguageHarness.load_checkpoint(ACOUSTIC_CKPT, seed=2026)
    org, lang = h.organism, h.organism.language
    n_coch = 3 * COCHLEA_BANDS
    sizes = [n_coch, lang.auditory.n, lang.stg.n, lang.vocal.n, org.sensory.n, org.wm.n, org.motor.n]
    offsets = np.r_[0, np.cumsum(sizes)[:-1]].astype(int)
    region_of = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])
    O = dict(zip(["coch", "a1", "stg", "voc", "sensory", "wm", "motor"], offsets))

    pre, post, w = [], [], []

    def add(r, c, v):
        pre.append(np.asarray(r)), post.append(np.asarray(c)), w.append(np.asarray(v))

    add(*matrix_edges(lang.W_coch_a1, O["coch"], O["a1"]))
    for pop, key in ((lang.auditory, "a1"), (lang.stg, "stg"), (lang.vocal, "voc"),
                     (org.sensory, "sensory"), (org.wm, "wm"), (org.motor, "motor")):
        add(*matrix_edges(pop.W, O[key], O[key], mask=pop.mask))
    # A1 → STG composite: A1 spikes pool into 24 bands, which feed the four temporal pools of each STG field.
    pooled = sum(lang.W_stg_in[:, p * COCHLEA_BANDS:(p + 1) * COCHLEA_BANDS] for p in range(4))
    a1_stg = lang.W_a1_pool @ pooled.T
    a1_stg[np.abs(a1_stg) < np.quantile(np.abs(a1_stg), 0.97)] = 0
    add(*matrix_edges(a1_stg, O["a1"], O["stg"]))
    # STG → vocal: lexical motor command projected onto the vocal population.
    stg_voc = lang.W_lex_vocal @ lang.W_voc_proj_in
    stg_voc[np.abs(stg_voc) < np.quantile(np.abs(stg_voc), 0.97)] = 0
    add(*matrix_edges(stg_voc, O["stg"], O["voc"]))
    # STG predictive transitions (STG → STG, learned sequence synapses).
    seq = lang.W_seq_z.copy()
    seq[np.abs(seq) < np.quantile(np.abs(seq), 0.995)] = 0
    add(*matrix_edges(seq, O["stg"], O["stg"]))
    # STG → working-memory stimulus cells (first columns of WM).
    add(*matrix_edges(org.W_lang_wm, O["stg"], O["wm"]))
    add(*matrix_edges(org.W_sens_wm, O["sensory"], O["wm"]))
    add(*matrix_edges(org.W_sm, O["sensory"], O["motor"], mask=org.W_sm_mask))
    pre, post, w = (np.concatenate(x) for x in (pre, post, w))

    rec = Recorder({"a1": (lang.auditory, O["a1"]), "stg": (lang.stg, O["stg"]), "voc": (lang.vocal, O["voc"]),
                    "sensory": (org.sensory, O["sensory"]), "wm": (org.wm, O["wm"]), "motor": (org.motor, O["motor"])})
    voc_lo, voc_hi = O["voc"], O["voc"] + sizes[3]
    frames, turns = [], []
    try:
        for k, prompt in enumerate(prompts):
            speaker = sample_speaker(np.random.default_rng(100 + k), held_out=True)
            start = len(rec.frames)
            turn = h.talk_turn(prompt, speaker=speaker, learn=False, social_feedback=False,
                               caregiver_echo=False, infant_directed=False, input_rng=np.random.default_rng(100 + k))
            rec.flush()
            seg = rec.frames[start:]
            # Hearing ends where the vocal cortex first fires; overlay the caregiver's cochleagram on that span.
            speak = next((i for i, f in enumerate(seg) if any(voc_lo <= x < voc_hi for x in f)), len(seg))
            coch = np.asarray(turn["heard"]["coch"], float)
            if coch.ndim == 2 and coch.size and speak:
                c = coch / max(1e-9, coch.max())
                onset = np.clip(np.diff(c, axis=0, prepend=0), 0, None)
                offset = np.clip(-np.diff(c, axis=0, prepend=0), 0, None)
                for i in range(speak):
                    t = min(c.shape[0] - 1, int(i * c.shape[0] / speak))
                    ids = np.r_[np.flatnonzero(c[t] > 0.45), COCHLEA_BANDS + np.flatnonzero(onset[t] > 0.12),
                                2 * COCHLEA_BANDS + np.flatnonzero(offset[t] > 0.12)]
                    seg[i] = sorted(set(seg[i]) | {int(x) for x in ids})
            base = len(frames)
            frames.extend(seg)
            turns.append(dict(prompt=prompt, voice=speaker.name, start=base, speak=base + speak, end=len(frames),
                              reply=str(turn.get("organism_pronunciation", "")),
                              closest=str(turn.get("closest_word", "")),
                              similarity=r3(turn.get("word_similarity", 0.0))))
    finally:
        rec.close()

    edges = sample_edges(pre, post, w, region_of, budget=1500)
    counts = pair_counts(pre, post, region_of)
    specs = [
        ("coch", "Cochlea input", "io", "24 bands × sustained / onset / offset"),
        ("a1", "A1 auditory", "spiking", "Tonotopic spiking auditory cortex"),
        ("stg", "STG lexicon", "spiking", "Self-organising sound memory (k-WTA assemblies)"),
        ("voc", "Vocal motor", "spiking", "Drives a 40-parameter vocal tract"),
        ("sensory", "Sensory", "spiking", "V2 body sensors"),
        ("wm", "Working memory", "spiking", "V2 working memory (receives lexical context)"),
        ("motor", "Motor WTA", "spiking", "V2 action selection"),
    ]
    regions = [dict(key=k, label=l, kind=kind, n=int(n), note=note) for (k, l, kind, note), n in zip(specs, sizes)]
    links = [dict(source=regions[a]["key"], target=regions[b]["key"], synapses=int(c))
             for (a, b), c in sorted(counts.items())]
    links.append(dict(source="voc", target="coch", synapses=None, label="self-hearing loop", external=True))
    summary = h.brain_summary()
    return dict(
        id="acoustic",
        title="Brain C · dual DA+ / DA− feedback",
        source="arena checkpoint brain_c_dual_feedback · frozen weights · three prompts from unfamiliar voices",
        regions=regions,
        region_of=region_of.tolist(),
        excitatory=np.r_[np.ones(n_coch, int), lang.auditory.excitatory, lang.stg.excitatory, lang.vocal.excitatory,
                         org.sensory.excitatory, org.wm.excitatory, org.motor.excitatory].astype(int).tolist(),
        edges=edges,
        links=links,
        frames=frames,
        turns=turns,
        totals=dict(units=int(sum(sizes)), spiking=int(sum(sizes[1:])), synapses=int(summary.get("language_synapses", 0)),
                    assemblies=int(summary.get("consolidated_assemblies", 0))),
        composite_note="A1→STG and STG→vocal edges are composite weights through the 24-band pooling and the vocal-tract projection.",
    )


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "brains")
    out.mkdir(parents=True, exist_ok=True)
    for fn in (export_v1, export_v2, export_acoustic):
        data = fn()
        path = out / f"{data['id']}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"{path}: {path.stat().st_size/1024:.0f} KB · {len(data['edges'])} edges · {len(data['frames'])} frames")


if __name__ == "__main__":
    main()
