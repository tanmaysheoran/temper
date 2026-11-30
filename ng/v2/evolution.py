"""Multi-seed evolutionary architecture optimization: GA + Pareto + Speciation + MAP-Elites + Curriculum.

Features (Sections 12, 14, 18, 19, 20):
- Fair round-robin compute allocation across N independent evolutionary seeds (default 5)
- Adaptive multi-stage evaluation budget (8 initial -> +16 promising -> validation re-eval)
- Performance-gated 8-component multi-objective fitness (silent networks receive 0 efficiency reward!)
- 4-objective Pareto frontier + architecture speciation + 2D MAP-Elites quality-diversity archive
- Stagnation detection with adaptive mutation & ES perturbations + random immigrants
- Progressive curriculum progression (never stops at initial temperature success!)
- Crash-safe per-generation atomic checkpoints with full RNG state & seamless resume
- Automatic recovery from individual evaluation failures, plus RAM & disk watchdogs
"""
from __future__ import annotations

import contextlib
import json
import math
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..store import atomic_json, dump, npz
from .config import (
    DEFAULT_GENOME_V2,
    FAST_MEMORY_RULES,
    GENE_KEYS_V2,
    GENE_SPEC_V2,
    genome_vector_v2,
    random_genome_v2,
    sanitize_genome_v2,
    total_units,
)
from .envs import (
    ProceduralRoom,
    derive_seed,
    eval_level2_oneshot,
    eval_level4_delayed_interleaved,
    eval_level5_continuous_generalization,
    eval_level6_contextual_causality,
    eval_level7_compositional,
    eval_level8_continual_and_retention,
    procedural_room_config,
    run_thermal_episode,
)
from .organism import NeuralOrganismV2
from .storage import (
    append_manifest,
    connect_v2,
    resource_usage,
    save_generation_episodes,
    save_neural_trace,
)


def mutate_genome_v2(
    parent: dict[str, Any], rng: np.random.Generator, rate: float = 0.18, scale: float = 0.20
) -> tuple[dict[str, Any], list[str]]:
    child = sanitize_genome_v2(parent)
    mutated: list[str] = []
    for k, (lo, hi, kind, log_scale) in GENE_SPEC_V2.items():
        if rng.random() >= rate:
            continue
        cur = float(child[k])
        if kind == "cat":
            opts = [v for v in range(int(lo), int(hi) + 1) if v != int(cur)]
            if opts:
                child[k] = int(rng.choice(opts))
                mutated.append(k)
        elif log_scale:
            span = math.log(hi) - math.log(lo)
            nv = math.exp(float(np.clip(math.log(max(cur, lo)) + rng.normal(0.0, scale * span), math.log(lo), math.log(hi))))
            nv = int(round(nv)) if kind == "int" else nv
            if nv != child[k]:
                child[k] = nv
                mutated.append(k)
        else:
            span = hi - lo
            nv = float(np.clip(cur + rng.normal(0.0, scale * span), lo, hi))
            nv = int(round(nv)) if kind == "int" else nv
            if nv != child[k]:
                child[k] = nv
                mutated.append(k)
    if not mutated:
        k = str(rng.choice(GENE_KEYS_V2))
        lo, hi, kind, log_scale = GENE_SPEC_V2[k]
        if kind == "cat":
            child[k] = int(rng.integers(int(lo), int(hi) + 1))
        elif log_scale:
            span = math.log(hi) - math.log(lo)
            nv = math.exp(float(np.clip(math.log(max(float(child[k]), lo)) + rng.normal(0.0, 0.22 * span), math.log(lo), math.log(hi))))
            child[k] = int(round(nv)) if kind == "int" else nv
        else:
            step = max(1.0, 0.18 * (hi - lo)) if kind == "int" else 0.18 * (hi - lo)
            nv = float(np.clip(float(child[k]) + rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.0) * step, lo, hi))
            child[k] = int(round(nv)) if kind == "int" else nv
        mutated.append(k)
    return sanitize_genome_v2(child), mutated


def crossover_genomes_v2(a: dict[str, Any], b: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    child = dict(DEFAULT_GENOME_V2)
    for k, (lo, hi, kind, _) in GENE_SPEC_V2.items():
        r = rng.random()
        if kind == "cat" or r < 0.45:
            child[k] = a[k] if rng.random() < 0.5 else b[k]
        elif r < 0.70:
            child[k] = b[k]
        else:
            alpha = float(rng.uniform(0.25, 0.75))
            v = alpha * float(a[k]) + (1.0 - alpha) * float(b[k])
            child[k] = int(round(v)) if kind == "int" else float(v)
    return sanitize_genome_v2(child)


def population_diversity_v2(genomes: list[dict[str, Any]]) -> float:
    if len(genomes) < 2:
        return 0.0
    mat = np.stack([genome_vector_v2(g) for g in genomes])
    diffs = mat[:, None, :] - mat[None, :, :]
    dists = np.sqrt(np.mean(diffs * diffs, axis=-1))
    iu = np.triu_indices(len(genomes), k=1)
    return float(np.mean(dists[iu]))


def assign_species(genomes: list[dict[str, Any]], threshold: float = 0.28) -> list[int]:
    """Compatibility-threshold speciation (NEAT-style) to preserve distinct architectural families."""
    vecs = [genome_vector_v2(g) for g in genomes]
    reps: list[np.ndarray] = []
    labels: list[int] = []
    for v in vecs:
        assigned = -1
        best_d = 1e9
        for sid, rep in enumerate(reps):
            d = float(np.sqrt(np.mean((v - rep) ** 2)))
            if d < threshold and d < best_d:
                best_d = d
                assigned = sid
        if assigned < 0:
            assigned = len(reps)
            reps.append(v)
        labels.append(assigned)
    return labels


def pareto_front_nd(objectives: list[tuple[float, ...]]) -> set[int]:
    n = len(objectives)
    dim = len(objectives[0]) if n else 0
    front: set[int] = set()
    for i in range(n):
        oi = objectives[i]
        dom = False
        for j in range(n):
            if i == j:
                continue
            oj = objectives[j]
            if all(oj[k] >= oi[k] for k in range(dim)) and any(oj[k] > oi[k] for k in range(dim)):
                dom = True
                break
        if not dom:
            front.add(i)
    return front


def compute_fitness_v2(metrics: dict[str, Any], cfg: dict[str, Any]) -> tuple[float, dict[str, float], tuple[float, float, float, float]]:
    """Performance-gated 8-component multi-objective fitness (Section 14).

    A silent or incompetent network receives ZERO efficiency/size bonus!
    """
    task_perf = float(np.clip(
        0.55 * metrics["l1_success"] + 0.30 * metrics["l1_maintenance"] + 0.15 * metrics["l1_speed"],
        0.0, 1.0,
    ))
    oneshot = float(np.clip(metrics["l2_oneshot"], 0.0, 1.0))
    generalization = float(np.clip(
        0.40 * metrics["l3_multiroom"] + 0.35 * metrics["l5_continuous"] + 0.25 * metrics["l6_contextual"],
        0.0, 1.0,
    ))
    retention = float(np.clip(metrics["l8_retention"], 0.0, 1.0))
    delayed = float(np.clip(metrics["l4_delayed_interleaved"], 0.0, 1.0))
    adaptation = float(np.clip(
        0.55 * metrics["l8_continual"] + 0.45 * metrics["l7_compositional"],
        0.0, 1.0,
    ))

    # Strict neural autonomy check: silent motor network gets zero competence!
    mean_motor_spikes = float(metrics.get("mean_motor_spikes", 0.0))
    autonomy_gate = float(np.clip(mean_motor_spikes / 15.0, 0.0, 1.0))

    raw_competence = (
        0.25 * task_perf + 0.20 * oneshot + 0.15 * generalization
        + 0.10 * retention + 0.10 * delayed + 0.10 * adaptation
    ) / 0.90
    # Quadratic performance gate before awarding efficiency/size rewards (Section 14)
    perf_gate = float(np.clip((raw_competence - 0.20) / 0.55, 0.0, 1.0) ** 2) * autonomy_gate

    mean_ops = float(metrics.get("mean_ops", 50000.0))
    mean_spikes = float(metrics.get("mean_spikes", 5000.0))
    units = float(metrics.get("total_units", 456.0))
    eff_raw = 0.5 * (1.0 / (1.0 + mean_ops / 80000.0)) + 0.5 * (1.0 / (1.0 + mean_spikes / 4000.0))
    size_raw = 1.0 / (1.0 + units / 456.0)
    efficiency = perf_gate * eff_raw
    size_score = perf_gate * size_raw

    w = cfg.get("fitness_weights", {
        "task_performance": 0.25,
        "oneshot_learning": 0.20,
        "generalization": 0.15,
        "memory_retention": 0.10,
        "delayed_credit": 0.10,
        "adaptation": 0.10,
        "efficiency": 0.05,
        "network_size": 0.05,
    })
    comps = {
        "task_performance": task_perf * autonomy_gate,
        "oneshot_learning": oneshot * autonomy_gate,
        "generalization": generalization * autonomy_gate,
        "memory_retention": retention * autonomy_gate,
        "delayed_credit": delayed * autonomy_gate,
        "adaptation": adaptation * autonomy_gate,
        "efficiency": efficiency,
        "network_size": size_score,
        "autonomy_gate": autonomy_gate,
        "perf_gate": perf_gate,
    }
    total = float(sum(float(w[k]) * comps[k] for k in w))
    # 4 Pareto objectives
    objs = (
        comps["task_performance"],
        0.5 * comps["oneshot_learning"] + 0.5 * comps["delayed_credit"],
        0.5 * comps["generalization"] + 0.5 * (0.5 * comps["memory_retention"] + 0.5 * comps["adaptation"]),
        0.5 * comps["efficiency"] + 0.5 * comps["network_size"],
    )
    return total, comps, objs


def evaluate_individual_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Process-pool worker evaluating one V2 individual with full error isolation."""
    t0 = time.perf_counter()
    ind_id = payload["id"]
    genome = sanitize_genome_v2(payload["genome"])
    split = payload["split"]
    seed_run = int(payload["seed_run"])
    gen = int(payload["gen"])
    stage = payload["stage"]  # 'initial' (8 eps), 'extended' (+16 eps), or 'validation'
    curr_lvl = int(payload["curriculum_level"])
    record_trace = bool(payload.get("record_trace", False))
    ep_offset = int(payload.get("ep_offset", 0))
    n_thermal = int(payload.get("n_thermal", 2))
    n_probes = int(payload.get("n_probes", 1))
    reach_budget = int(payload.get("reach_budget", 64))
    window = int(payload.get("window", 32))

    try:
        l1_s, l1_m, l1_spd, ops_l, spk_l, mspk_l = [], [], [], [], [], []
        l2_l, l3_l, l4_l, l5_l, l6_l, l7_l, l8_c, l8_r = [], [], [], [], [], [], [], []
        saved_temps = []
        saved_actions = []
        saved_trace: list[dict[str, Any]] = []
        n_eps = 0

        # 1. Level 1 autonomous thermal regulation episodes
        for r in range(n_thermal):
            idx = ep_offset + r
            aseed = derive_seed(split, "agent", seed_run, gen, idx)
            rseed = derive_seed(split, "L1_room", gen, idx)
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            room = ProceduralRoom(rseed, procedural_room_config(split, 1, gen * 100 + idx))
            m, traj = run_thermal_episode(
                org, room, reach_budget=reach_budget, window=window,
                record_traces=(record_trace and r == 0),
            )
            l1_s.append(float(m["success"]))
            l1_m.append(float(m["maintenance"]))
            entry = m["time_to_target"]
            l1_spd.append(max(0.0, 1.0 - (entry - 1.0) / reach_budget) if entry is not None else 0.0)
            ops_l.append(float(m.get("ops", 0)))
            spk_l.append(float(m.get("spikes", 0)))
            mspk_l.append(float(m.get("motor_spikes", 0)))
            saved_temps.append(traj["temperature"].astype(np.float32))
            saved_actions.append(traj["action"].astype(np.int8))
            if record_trace and r == 0:
                saved_trace = traj["traces"]
            n_eps += 1

        # 2. Level 2 one-shot recall
        for r in range(n_probes):
            idx = ep_offset + r
            org = NeuralOrganismV2(genome, derive_seed(split, "L2_ag", seed_run, gen, idx), n_actions=5)
            m2 = eval_level2_oneshot(org, split, gen * 50 + idx, demos=1)
            l2_l.append(0.5 * m2["accuracy"] + 0.5 * m2["qualified_recall"])
            n_eps += 1

        # 3. Level 4 delayed + interleaved causal attribution
        for r in range(n_probes):
            idx = ep_offset + r
            org = NeuralOrganismV2(genome, derive_seed(split, "L4_ag", seed_run, gen, idx), n_actions=5)
            m4 = eval_level4_delayed_interleaved(org, split, gen * 50 + idx, delay=3, interleaved=True)
            l4_l.append(0.5 * m4["recall_accuracy"] + 0.5 * m4["ac_choice_accuracy"])
            n_eps += 1

        # 4. Level 3 diverse multi-room generalization
        for r in range(n_probes):
            idx = ep_offset + r
            org = NeuralOrganismV2(genome, derive_seed(split, "L3_ag", seed_run, gen, idx), n_actions=5)
            room3 = ProceduralRoom(derive_seed(split, "L3_rm", gen, idx), procedural_room_config(split, 3, gen * 50 + idx))
            m3, _ = run_thermal_episode(org, room3, reach_budget=reach_budget, window=window)
            l3_l.append(0.6 * m3["success"] + 0.4 * m3["maintenance"])
            n_eps += 1

        # 5. Progressive curriculum levels (L5 continuous, L6 context, L7 compositional, L8 continual+retention)
        for r in range(n_probes):
            idx = ep_offset + r
            if curr_lvl >= 2:
                org5 = NeuralOrganismV2(genome, derive_seed(split, "L5_ag", seed_run, gen, idx), n_actions=5)
                m5 = eval_level5_continuous_generalization(org5, split, gen * 50 + idx)
                l5_l.append(0.5 * m5["zero_shot_continuous_ac_choice"] + 0.5 * m5["continuous_room_maintenance"])
                n_eps += 1
            else:
                l5_l.append(l3_l[-1])

            if curr_lvl >= 2:
                org6 = NeuralOrganismV2(genome, derive_seed(split, "L6_ag", seed_run, gen, idx), n_actions=5)
                m6 = eval_level6_contextual_causality(org6, split, gen * 50 + idx)
                l6_l.append(m6["context_accuracy"])
                n_eps += 1
            else:
                l6_l.append(l2_l[-1])

            if curr_lvl >= 3:
                org7 = NeuralOrganismV2(genome, derive_seed(split, "L7_ag", seed_run, gen, idx), n_actions=6)
                m7 = eval_level7_compositional(org7, split, gen * 50 + idx, "power_ac" if (idx % 2 == 0) else "vent_ac")
                l7_l.append(m7["accuracy"])
                n_eps += 1
            else:
                l7_l.append(l2_l[-1])

            # Level 8 continual learning + distractor retention (distractors scale with curriculum!)
            dist_n = 20 if stage == "initial" else (60 if curr_lvl >= 3 else 30)
            org8 = NeuralOrganismV2(genome, derive_seed(split, "L8_ag", seed_run, gen, idx), n_actions=5)
            m8 = eval_level8_continual_and_retention(org8, split, gen * 50 + idx, n_rooms=3 if stage == "initial" else 5, distractors=dist_n)
            l8_c.append(m8["after_continual_accuracy"])
            l8_r.append(0.5 * m8["retention_after_distractors"] + 0.5 * m8["retention_action_choice"])
            n_eps += 1

        agg = {
            "l1_success": float(np.mean(l1_s)),
            "l1_maintenance": float(np.mean(l1_m)),
            "l1_speed": float(np.mean(l1_spd)),
            "l2_oneshot": float(np.mean(l2_l)),
            "l3_multiroom": float(np.mean(l3_l)),
            "l4_delayed_interleaved": float(np.mean(l4_l)),
            "l5_continuous": float(np.mean(l5_l)),
            "l6_contextual": float(np.mean(l6_l)),
            "l7_compositional": float(np.mean(l7_l)),
            "l8_continual": float(np.mean(l8_c)),
            "l8_retention": float(np.mean(l8_r)),
            "mean_ops": float(np.mean(ops_l)),
            "mean_spikes": float(np.mean(spk_l)),
            "mean_motor_spikes": float(np.mean(mspk_l)),
            "total_units": float(total_units(genome)),
            "n_episodes": int(n_eps),
        }
        return {
            "id": ind_id,
            "ok": True,
            "error": "",
            "metrics": agg,
            "temps": np.stack(saved_temps) if saved_temps else np.empty((0, 0), dtype=np.float32),
            "actions": np.stack(saved_actions) if saved_actions else np.empty((0, 0), dtype=np.int8),
            "trace": saved_trace,
            "seconds": time.perf_counter() - t0,
        }
    except Exception as exc:
        return {
            "id": ind_id,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
            "metrics": {
                "l1_success": 0.0, "l1_maintenance": 0.0, "l1_speed": 0.0,
                "l2_oneshot": 0.0, "l3_multiroom": 0.0, "l4_delayed_interleaved": 0.0,
                "l5_continuous": 0.0, "l6_contextual": 0.0, "l7_compositional": 0.0,
                "l8_continual": 0.0, "l8_retention": 0.0,
                "mean_ops": 1e9, "mean_spikes": 0.0, "mean_motor_spikes": 0.0,
                "total_units": float(total_units(genome)), "n_episodes": 0,
            },
            "temps": np.empty((0, 0), dtype=np.float32),
            "actions": np.empty((0, 0), dtype=np.int8),
            "trace": [],
            "seconds": time.perf_counter() - t0,
        }


def _merge_metrics(m1: dict[str, Any], m2: dict[str, Any], w1: float = 0.35, w2: float = 0.65) -> dict[str, Any]:
    out = {}
    for k in m1:
        if k == "n_episodes":
            out[k] = int(m1[k] + m2[k])
        elif k == "total_units":
            out[k] = float(m1[k])
        else:
            out[k] = float(w1 * m1[k] + w2 * m2[k])
    return out


class SeedEvolutionState:
    """State of one independent evolutionary seed (persisted atomically every generation)."""

    def __init__(self, seed_run: int, base_seed: int, pop_size: int, mutation_rate: float) -> None:
        self.seed_run = int(seed_run)
        self.evo_seed = int(base_seed + seed_run * 10007)
        self.rng = np.random.default_rng(self.evo_seed)
        self.gen = 0
        self.curriculum_level = 1  # Progresses 1 -> 2 -> 3 -> 4 based on validation competence!
        self.stagnation_gens = 0
        self.best_val_ever = -1.0
        self.champion: dict[str, Any] | None = None
        # 2D MAP-Elites archive keyed by "(size_bin, fast_rule)"
        self.map_elites: dict[str, dict[str, Any]] = {}
        self.population = self._init_population(pop_size, mutation_rate)

    def _init_population(self, pop_size: int, rate: float) -> list[dict[str, Any]]:
        pop: list[dict[str, Any]] = [{
            "id": f"s{self.seed_run}_g00000_i000",
            "genome": sanitize_genome_v2(DEFAULT_GENOME_V2),
            "parents": [],
            "mutation": ["default_seed"],
        }]
        # Seed one clean representative of every fast memory rule & AdEx neuron type so diversity starts high!
        for r_idx in range(len(FAST_MEMORY_RULES)):
            if len(pop) >= pop_size:
                break
            g = sanitize_genome_v2({**DEFAULT_GENOME_V2, "fast_rule": r_idx, "neuron_type": r_idx % 2})
            pop.append({
                "id": f"s{self.seed_run}_g00000_i{len(pop):03d}",
                "genome": g,
                "parents": ["rule_seed"],
                "mutation": [f"init_{FAST_MEMORY_RULES[r_idx]}"],
            })
        while len(pop) < pop_size:
            idx = len(pop)
            if idx < pop_size // 2:
                g, muts = mutate_genome_v2(DEFAULT_GENOME_V2, self.rng, rate=min(0.55, rate * 2.0), scale=0.25)
                pop.append({"id": f"s{self.seed_run}_g00000_i{idx:03d}", "genome": g, "parents": ["default_seed"], "mutation": muts})
            else:
                pop.append({"id": f"s{self.seed_run}_g00000_i{idx:03d}", "genome": random_genome_v2(self.rng), "parents": [], "mutation": ["random_init"]})
        return pop

    def to_checkpoint(self, extra: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed_run": self.seed_run,
            "evo_seed": self.evo_seed,
            "gen": self.gen,
            "curriculum_level": self.curriculum_level,
            "stagnation_gens": self.stagnation_gens,
            "best_val_ever": self.best_val_ever,
            "champion": self.champion,
            "map_elites": self.map_elites,
            "next_population": self.population,
            "rng_state": self.rng.bit_generator.state,
            **extra,
        }

    @classmethod
    def from_checkpoint(cls, ck: dict[str, Any]) -> "SeedEvolutionState":
        obj = cls.__new__(cls)
        obj.seed_run = int(ck["seed_run"])
        obj.evo_seed = int(ck["evo_seed"])
        obj.rng = np.random.default_rng(obj.evo_seed)
        obj.rng.bit_generator.state = ck["rng_state"]
        obj.gen = int(ck["gen"]) + 1
        obj.curriculum_level = int(ck.get("curriculum_level", 1))
        obj.stagnation_gens = int(ck.get("stagnation_gens", 0))
        obj.best_val_ever = float(ck.get("best_val_ever", -1.0))
        obj.champion = ck.get("champion")
        obj.map_elites = dict(ck.get("map_elites", {}))
        obj.population = list(ck["next_population"])
        return obj


def _update_map_elites(archive: dict[str, dict[str, Any]], entry: dict[str, Any], fitness: float) -> None:
    units = total_units(entry["genome"])
    size_bin = 0 if units < 320 else (1 if units < 520 else (2 if units < 760 else 3))
    rule_bin = int(entry["genome"]["fast_rule"])
    key = f"sz{size_bin}_r{rule_bin}"
    prev = archive.get(key)
    if prev is None or fitness > float(prev["fitness"]):
        archive[key] = {"id": entry["id"], "genome": entry["genome"], "fitness": float(fitness), "units": units}


def run_multi_seed_evolution(
    run_dir: Path,
    cfg: dict[str, Any],
    *,
    resume: bool = False,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Execute fair round-robin multi-seed V2 evolution with adaptive budget, checkpoints, and watchdogs."""
    n_seeds = int(cfg.get("independent_seeds", 5))
    pop_size = int(cfg.get("population", 64))
    max_gens = int(cfg.get("max_generations", 5000))
    base_seed = int(cfg.get("seed", 2026))
    base_mut = float(cfg.get("mutation_rate", 0.18))
    workers = int(cfg.get("workers", 4))
    promising_k = min(pop_size, int(cfg.get("promising_k", 12)))
    init_thermal = int(cfg.get("initial_thermal_eps", 2))
    init_probes = int(cfg.get("initial_probe_eps", 1))
    ext_thermal = int(cfg.get("extended_thermal_eps", 3))
    ext_probes = int(cfg.get("extended_probe_eps", 2))
    val_thermal = int(cfg.get("validation_thermal_eps", 6))
    val_probes = int(cfg.get("validation_probe_eps", 3))
    reach_budget = int(cfg.get("reach_budget", 64))
    window = int(cfg.get("window", 32))
    trace_every = int(cfg.get("trace_every_gens", 15))
    state_save_every = int(cfg.get("state_save_every_gens", 10))
    progress_interval = float(cfg.get("progress_interval_seconds", 1800.0))
    max_storage_gib = float(cfg.get("max_storage_gib", 40.0))
    min_disk_free_gib = float(cfg.get("min_disk_free_gib", 2.0))
    max_ram_pct = float(cfg.get("max_ram_pct", 88.0))
    early_stopping = bool(cfg.get("early_stopping", False))

    total_budget_s = float(cfg.get("runtime_budget_hours", 8.0)) * 3600.0
    reserve_s = float(cfg.get("final_eval_reserve_minutes", 45.0)) * 60.0
    search_budget_s = max(10.0, total_budget_s - reserve_s)
    if "max_search_seconds" in cfg:
        search_budget_s = float(cfg["max_search_seconds"])

    # Load or initialize all independent seed states
    states: list[SeedEvolutionState] = []
    for s_idx in range(n_seeds):
        ck_dir = run_dir / "checkpoints" / f"seed_{s_idx}"
        ck_dir.mkdir(parents=True, exist_ok=True)
        cks = sorted(ck_dir.glob("gen_*.json"))
        if resume and cks:
            latest_ck = json.loads(cks[-1].read_text(encoding="utf-8"))
            states.append(SeedEvolutionState.from_checkpoint(latest_ck))
        else:
            states.append(SeedEvolutionState(s_idx, base_seed, pop_size, base_mut))

    t_wall0 = time.perf_counter()
    last_progress_t = t_wall0
    stopped_reason = "completed"
    total_evals = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            elapsed = time.perf_counter() - t_wall0
            if elapsed >= search_budget_s:
                stopped_reason = f"runtime_budget_reached ({elapsed:.1f}s / {search_budget_s:.1f}s)"
                break

            # Select next seed with the fewest completed generations (strictly fair compute distribution!)
            active_seeds = [st for st in states if st.gen < max_gens]
            if not active_seeds:
                stopped_reason = f"max_generations_reached ({max_gens} per seed)"
                break
            st = min(active_seeds, key=lambda x: (x.gen, x.seed_run))

            # Resource safety watchdogs (disk & RAM)
            res_u = resource_usage(run_dir)
            if res_u["run_disk_gib"] >= max_storage_gib or res_u["disk_free_gib"] < min_disk_free_gib:
                stopped_reason = f"storage_safety_limit (used={res_u['run_disk_gib']:.2f}GiB free={res_u['disk_free_gib']:.2f}GiB)"
                break
            if res_u["ram_used_pct"] >= max_ram_pct:
                stopped_reason = f"ram_safety_limit ({res_u['ram_used_pct']:.1f}%)"
                break

            gen = st.gen
            gen_t0 = time.perf_counter()

            # Stage A: Initial development evaluation for all pop_size individuals
            stage_a_tasks = [
                {
                    "id": entry["id"], "genome": entry["genome"], "split": "selection",
                    "seed_run": st.seed_run, "gen": gen, "stage": "initial",
                    "curriculum_level": st.curriculum_level, "ep_offset": 0,
                    "n_thermal": init_thermal, "n_probes": init_probes,
                    "reach_budget": reach_budget, "window": window,
                    "record_trace": (gen == 0 and i == 0),
                }
                for i, entry in enumerate(st.population)
            ]
            chunk_a = max(1, len(stage_a_tasks) // (workers * 2))
            stage_a_res = list(pool.map(evaluate_individual_worker, stage_a_tasks, chunksize=chunk_a))
            by_id = {r["id"]: r for r in stage_a_res}

            # Preliminary fitness ranking to pick promising top-K for extended Stage B evaluation!
            prelim = []
            for entry in st.population:
                r = by_id[entry["id"]]
                fit, comps, objs = compute_fitness_v2(r["metrics"], cfg)
                prelim.append((entry, r, fit, comps, objs))
            prelim_order = sorted(range(len(prelim)), key=lambda i: prelim[i][2], reverse=True)

            # Stage B: Additional evaluation episodes for top promising individuals (eliminates lucky flukes!)
            if promising_k > 0 and ext_thermal > 0:
                top_indices = prelim_order[:promising_k]
                stage_b_tasks = [
                    {
                        "id": prelim[i][0]["id"], "genome": prelim[i][0]["genome"], "split": "curriculum",
                        "seed_run": st.seed_run, "gen": gen, "stage": "extended",
                        "curriculum_level": st.curriculum_level, "ep_offset": 100,
                        "n_thermal": ext_thermal, "n_probes": ext_probes,
                        "reach_budget": reach_budget, "window": window, "record_trace": False,
                    }
                    for i in top_indices
                ]
                stage_b_res = list(pool.map(evaluate_individual_worker, stage_b_tasks, chunksize=1))
                for rb in stage_b_res:
                    ra = by_id[rb["id"]]
                    if rb["ok"] and ra["ok"]:
                        ra["metrics"] = _merge_metrics(ra["metrics"], rb["metrics"], w1=0.38, w2=0.62)
                        ra["seconds"] += rb["seconds"]

            # Final generation scoring, Pareto frontier, speciation, & MAP-Elites update
            scored = []
            obj_list = []
            genomes_list = [e["genome"] for e in st.population]
            species_ids = assign_species(genomes_list)
            for idx, entry in enumerate(st.population):
                r = by_id[entry["id"]]
                fit, comps, objs = compute_fitness_v2(r["metrics"], cfg)
                scored.append((entry, r, fit, comps, objs, species_ids[idx]))
                obj_list.append(objs)
                _update_map_elites(st.map_elites, entry, fit)

            pareto_ids = pareto_front_nd(obj_list)
            order = sorted(range(len(scored)), key=lambda i: scored[i][2], reverse=True)
            best_idx, worst_idx = order[0], order[-1]
            best_entry, best_r, best_fit, best_comps, _, _ = scored[best_idx]
            worst_entry, worst_r, worst_fit, _, _, _ = scored[worst_idx]
            fits = [s[2] for s in scored]
            mean_fit = float(np.mean(fits))
            med_fit = float(np.median(fits))
            var_fit = float(np.var(fits))
            div = population_diversity_v2(genomes_list)
            n_species = len(set(species_ids))
            mean_units = float(np.mean([s[1]["metrics"]["total_units"] for s in scored]))
            mean_ops = float(np.mean([s[1]["metrics"]["mean_ops"] for s in scored]))

            # Stage C: Validate generation leader on strictly separate `validation` split!
            record_champ_trace = (gen == 0) or (gen % trace_every == 0)
            val_task = {
                "id": best_entry["id"], "genome": best_entry["genome"], "split": "validation",
                "seed_run": st.seed_run, "gen": gen, "stage": "validation",
                "curriculum_level": max(2, st.curriculum_level), "ep_offset": 500,
                "n_thermal": val_thermal, "n_probes": val_probes,
                "reach_budget": reach_budget, "window": window,
                "record_trace": record_champ_trace,
            }
            val_res = evaluate_individual_worker(val_task)
            val_fit, val_comps, _ = compute_fitness_v2(val_res["metrics"], cfg)
            is_breakthrough = val_fit > st.best_val_ever + 1e-4

            # Save full neural traces for gen 0, periodic champions, breakthroughs, and periodic representative failures
            trace_rel = ""
            if is_breakthrough or record_champ_trace:
                if not val_res["trace"]:
                    # Capture exemplar trace on breakthrough!
                    val_task["record_trace"] = True
                    val_task["n_thermal"] = 1
                    val_task["n_probes"] = 1
                    tr_res = evaluate_individual_worker(val_task)
                    val_res["trace"] = tr_res["trace"]
                if val_res["trace"]:
                    trace_rel = save_neural_trace(
                        run_dir, f"s{st.seed_run}_g{gen:05d}_{'breakthrough' if is_breakthrough else 'champ'}",
                        val_res["trace"],
                    )
            if gen % (trace_every * 2) == 0:
                # Capture representative failure trace for worst individual
                fail_task = {
                    "id": worst_entry["id"], "genome": worst_entry["genome"], "split": "validation",
                    "seed_run": st.seed_run, "gen": gen, "stage": "validation",
                    "curriculum_level": st.curriculum_level, "ep_offset": 900,
                    "n_thermal": 1, "n_probes": 1, "reach_budget": reach_budget, "window": window,
                    "record_trace": True,
                }
                fail_res = evaluate_individual_worker(fail_task)
                if fail_res["trace"]:
                    save_neural_trace(run_dir, f"s{st.seed_run}_g{gen:05d}_failure", fail_res["trace"])

            # Save champion trained neural state NPZ (on breakthroughs, gen 0, or every state_save_every gens)
            state_rel = ""
            if is_breakthrough or gen == 0 or (gen % state_save_every == 0):
                champ_org = NeuralOrganismV2(best_entry["genome"], derive_seed("validation", "champ_state", st.seed_run, gen), n_actions=5)
                c_room = ProceduralRoom(derive_seed("validation", "champ_rm", gen), procedural_room_config("validation", 1, gen))
                run_thermal_episode(champ_org, c_room, reach_budget=reach_budget, window=window)
                state_path = run_dir / "checkpoints" / f"seed_{st.seed_run}" / f"gen_{gen:05d}_best.npz"
                npz(state_path, champ_org.state())
                state_rel = str(state_path.relative_to(run_dir))

            if is_breakthrough or st.champion is None:
                st.best_val_ever = val_fit
                st.stagnation_gens = 0
                st.champion = {
                    "id": best_entry["id"],
                    "seed_run": st.seed_run,
                    "gen": gen,
                    "genome": best_entry["genome"],
                    "validation_fitness": val_fit,
                    "validation_metrics": val_res["metrics"],
                    "validation_components": val_comps,
                    "state_path": state_rel or (st.champion["state_path"] if st.champion else ""),
                    "trace_path": trace_rel,
                }
            else:
                st.stagnation_gens += 1

            # Progressive curriculum promotion (Section 20: NEVER stop at initial temperature success!)
            vm = val_res["metrics"]
            if st.curriculum_level == 1 and vm["l1_success"] >= 0.65 and vm["l2_oneshot"] >= 0.80:
                st.curriculum_level = 2
                append_manifest(run_dir, {"event": "curriculum_promoted", "seed_run": st.seed_run, "gen": gen, "level": 2})
            elif st.curriculum_level == 2 and vm["l1_success"] >= 0.75 and vm["l5_continuous"] >= 0.65:
                st.curriculum_level = 3
                append_manifest(run_dir, {"event": "curriculum_promoted", "seed_run": st.seed_run, "gen": gen, "level": 3})
            elif st.curriculum_level == 3 and vm["l7_compositional"] >= 0.60 and vm["l4_delayed_interleaved"] >= 0.70:
                st.curriculum_level = 4
                append_manifest(run_dir, {"event": "curriculum_promoted", "seed_run": st.seed_run, "gen": gen, "level": 4})

            # Construct next generation with Elitism + Pareto + Speciation + MAP-Elites + Stagnation adaptation!
            elite_n = max(3, pop_size // 10)
            elites = set(order[:elite_n])
            pareto_extra = [i for i in order if i in pareto_ids and i not in elites][:3]
            # Preserve best representative from distinct architectural species
            species_best: list[int] = []
            seen_sp = {species_ids[i] for i in elites}
            for i in order:
                if species_ids[i] not in seen_sp:
                    species_best.append(i)
                    seen_sp.add(species_ids[i])
                    if len(species_best) >= 3:
                        break
            selected_set = elites | set(pareto_extra) | set(species_best)

            # Adaptive mutation boost during stagnation
            mut_rate = min(0.45, base_mut * (1.55 if st.stagnation_gens >= 8 else 1.0))
            mut_scale = 0.28 if st.stagnation_gens >= 8 else 0.19
            immigrant_prob = 0.16 if st.stagnation_gens >= 8 else 0.08

            next_gen = gen + 1
            next_pop: list[dict[str, Any]] = []
            for idx in sorted(selected_set, key=lambda i: scored[i][2], reverse=True):
                src = scored[idx][0]
                tag = "elite" if idx in elites else ("pareto" if idx in pareto_extra else "species")
                next_pop.append({
                    "id": f"s{st.seed_run}_g{next_gen:05d}_i{len(next_pop):03d}",
                    "genome": sanitize_genome_v2(src["genome"]),
                    "parents": [src["id"]],
                    "mutation": [tag],
                })

            # Fitness-shared breeding pool across top half + MAP-Elites archive
            sp_counts = {sid: species_ids.count(sid) for sid in set(species_ids)}
            adj_fits = [scored[i][2] / (1.0 + 0.15 * sp_counts[species_ids[i]]) for i in range(len(scored))]
            pool_ids = sorted(range(len(scored)), key=lambda i: adj_fits[i], reverse=True)[: max(6, pop_size // 2)]
            me_vals = list(st.map_elites.values())

            while len(next_pop) < pop_size:
                k = len(next_pop)

                def _tourn() -> int:
                    cand = st.rng.choice(pool_ids, size=min(3, len(pool_ids)), replace=False)
                    return int(max(cand, key=lambda idx: adj_fits[idx]))

                u = st.rng.random()
                if u < immigrant_prob:
                    g_child = random_genome_v2(st.rng)
                    parents, muts = [], ["immigrant"]
                elif u < immigrant_prob + 0.12 and me_vals:
                    # MAP-Elites niche parent perturbation (quality-diversity exploration!)
                    niche = me_vals[int(st.rng.integers(len(me_vals)))]
                    g_child, muts = mutate_genome_v2(niche["genome"], st.rng, rate=mut_rate, scale=mut_scale)
                    parents, muts = [niche["id"]], ["map_elites", *muts]
                elif u < immigrant_prob + 0.52:
                    p1, p2 = _tourn(), _tourn()
                    base = crossover_genomes_v2(scored[p1][0]["genome"], scored[p2][0]["genome"], st.rng)
                    g_child, muts = mutate_genome_v2(base, st.rng, rate=mut_rate, scale=mut_scale)
                    parents = [scored[p1][0]["id"], scored[p2][0]["id"]]
                    muts = ["crossover", *muts]
                else:
                    p1 = _tourn()
                    # ES-style gentle fine-scale perturbation on 25% of mutations
                    sc = 0.08 if st.rng.random() < 0.25 else mut_scale
                    g_child, muts = mutate_genome_v2(scored[p1][0]["genome"], st.rng, rate=mut_rate, scale=sc)
                    parents = [scored[p1][0]["id"]]
                    if sc == 0.08:
                        muts = ["es_fine", *muts]
                next_pop.append({
                    "id": f"s{st.seed_run}_g{next_gen:05d}_i{k:03d}",
                    "genome": g_child,
                    "parents": parents,
                    "mutation": muts,
                })

            # Save compressed batched episode trajectories for this generation
            batch_traj = {}
            valid_t = [s[1]["temps"] for s in scored if s[1]["temps"].size > 0]
            valid_a = [s[1]["actions"] for s in scored if s[1]["actions"].size > 0]
            if valid_t:
                batch_traj["temperatures"] = np.concatenate(valid_t, axis=0)
                batch_traj["actions"] = np.concatenate(valid_a, axis=0)
                batch_traj["fitness"] = np.asarray(fits, dtype=np.float32)
            ep_batch_rel = save_generation_episodes(run_dir, st.seed_run, gen, batch_traj)

            # Commit atomic generation checkpoint BEFORE moving st.population
            st.population = next_pop
            ck_rel = f"checkpoints/seed_{st.seed_run}/gen_{gen:05d}.json"
            gen_sec = time.perf_counter() - gen_t0
            res_after = resource_usage(run_dir)

            ck_payload = st.to_checkpoint({
                "best_id": best_entry["id"],
                "best_genome": best_entry["genome"],
                "best_state": state_rel or (st.champion["state_path"] if st.champion else ""),
                "fitness_best": best_fit,
                "fitness_median": med_fit,
                "fitness_mean": mean_fit,
                "fitness_worst": worst_fit,
                "diversity": div,
                "pareto_size": len(pareto_ids),
                "species_count": n_species,
                "validation_fitness": val_fit,
                "validation_metrics": val_res["metrics"],
                "episode_batch": ep_batch_rel,
                "seconds": gen_sec,
            })
            atomic_json(run_dir / ck_rel, ck_payload)

            # Persist generation & all individuals to SQLite WAL
            with contextlib.closing(connect_v2(run_dir)) as db:
                ind_rows = []
                for idx, (entry, r, fit, comps, objs, sp_id) in enumerate(scored):
                    sel_tag = "elite" if idx in elites else ("pareto" if idx in pareto_extra else ("species" if idx in species_best else "discarded"))
                    ind_rows.append((
                        entry["id"], st.seed_run, gen, dump(entry["parents"]), dump(entry["genome"]),
                        dump(entry["mutation"]), int(sp_id), int(st.curriculum_level), float(fit),
                        dump(comps), dump(list(objs)), sel_tag, int(r["metrics"]["n_episodes"]),
                        float(r["seconds"]), str(r["error"]),
                    ))
                db.executemany("INSERT OR REPLACE INTO individuals VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", ind_rows)
                db.execute(
                    "INSERT OR REPLACE INTO generations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        st.seed_run, gen, pop_size, int(st.curriculum_level),
                        best_fit, med_fit, mean_fit, worst_fit, var_fit, div,
                        len(pareto_ids), n_species, val_fit,
                        float(vm["l1_success"]), float(vm["l2_oneshot"]),
                        float(vm["l4_delayed_interleaved"]), float(vm["l8_retention"]),
                        float(vm["mean_motor_spikes"]), mean_units, mean_ops,
                        gen_sec, res_after["ram_mib"], res_after["run_disk_mib"],
                        best_entry["id"], worst_entry["id"], dump(st.champion), ck_rel,
                    ),
                )
                db.commit()

            total_evals += pop_size
            st.gen += 1

            print(
                f"[seed {st.seed_run} gen {gen:04d} C{st.curriculum_level}] "
                f"mean={mean_fit:.4f} best={best_fit:.4f} val={val_fit:.4f} "
                f"(L1={vm['l1_success']:.2f} L2={vm['l2_oneshot']:.2f} L4={vm['l4_delayed_interleaved']:.2f} "
                f"L5={vm['l5_continuous']:.2f} L8r={vm['l8_retention']:.2f}) "
                f"div={div:.3f} sp={n_species} me={len(st.map_elites)} "
                f"ram={res_after['ram_mib']:.0f}MiB disk={res_after['run_disk_mib']:.1f}MiB {gen_sec:.1f}s",
                flush=True,
            )

            # Periodic progress report (every 30 minutes by default)
            now = time.perf_counter()
            if progress_callback is not None and (now - last_progress_t) >= progress_interval:
                try:
                    progress_callback(run_dir, now - t_wall0, states)
                except Exception as pexc:
                    print(f"[progress-report-warn] {pexc}", flush=True)
                last_progress_t = now

            if early_stopping and all(s.gen >= int(cfg.get("min_generations", 10)) for s in states):
                if vm["l1_success"] >= 0.92 and vm["l2_oneshot"] >= 0.92 and vm["l4_delayed_interleaved"] >= 0.85:
                    stopped_reason = f"early_stopping_criteria_met_at_gen_{gen}"
                    break

    # Select overall validation champion across all independent seeds
    champions = [st.champion for st in states if st.champion is not None]
    best_champ = max(champions, key=lambda c: float(c["validation_fitness"])) if champions else {
        "id": "default_v2", "seed_run": 0, "gen": -1,
        "genome": sanitize_genome_v2(DEFAULT_GENOME_V2),
        "validation_fitness": 0.0, "validation_metrics": {}, "state_path": "",
    }
    return {
        "stopped_reason": stopped_reason,
        "elapsed_seconds": time.perf_counter() - t_wall0,
        "total_individuals_evaluated": total_evals,
        "generations_per_seed": {st.seed_run: st.gen for st in states},
        "curriculum_per_seed": {st.seed_run: st.curriculum_level for st in states},
        "seed_champions": champions,
        "overall_champion": best_champ,
        "map_elites_counts": {st.seed_run: len(st.map_elites) for st in states},
    }
