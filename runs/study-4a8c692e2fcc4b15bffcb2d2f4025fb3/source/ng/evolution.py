"""Evolutionary architecture search with multi-objective fitness and checkpointing."""
from __future__ import annotations

import contextlib
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .evaluate import evaluate, task
from .model import DEFAULT_GENOME
from .store import atomic_json, connect, derive, dump

# (low, high, kind, log_scale)
GENE_SPEC = {
    "sensory": (8, 48, "int", False),
    "recurrent": (16, 160, "int", False),
    "value": (4, 24, "int", False),
    "motor": (5, 24, "int", False),
    "memory_capacity": (16, 192, "int", False),
    "density": (0.04, 0.50, "float", False),
    "recurrent_density": (0.02, 0.40, "float", False),
    "strength": (0.10, 1.50, "float", False),
    "exc_fraction": (0.45, 0.95, "float", False),
    "threshold": (0.40, 2.20, "float", False),
    "membrane_decay": (0.40, 0.96, "float", False),
    "refractory": (0, 6, "int", False),
    "plasticity": (0.001, 0.10, "float", True),
    "stdp_window": (1.5, 15.0, "float", False),
    "eligibility_decay": (0.50, 0.98, "float", False),
    "consolidation": (0.005, 0.30, "float", True),
    "memory_decay": (0.00005, 0.02, "float", True),
    "structural_rate": (0.0, 0.12, "float", False),
    "prune_threshold": (0.01, 0.25, "float", False),
    "reward_strength": (0.10, 3.00, "float", False),
    "exploration": (0.005, 0.30, "float", True),
}
GENE_KEYS = tuple(GENE_SPEC.keys())


def sanitize_genome(genome: dict) -> dict:
    out = dict(DEFAULT_GENOME)
    out.update(genome)
    for k, (lo, hi, kind, _) in GENE_SPEC.items():
        v = float(out[k])
        v = min(float(hi), max(float(lo), v))
        out[k] = int(round(v)) if kind == "int" else float(v)
    out["n_actions"] = int(out.get("n_actions", 5))
    return out


def random_genome(rng: np.random.Generator) -> dict:
    g = dict(DEFAULT_GENOME)
    for k, (lo, hi, kind, log_scale) in GENE_SPEC.items():
        if log_scale:
            v = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
        else:
            v = float(rng.uniform(lo, hi))
        g[k] = int(round(v)) if kind == "int" else v
    return sanitize_genome(g)


def mutate_genome(parent: dict, rng: np.random.Generator, rate: float, scale: float = 0.22) -> tuple[dict, list[str]]:
    child = sanitize_genome(parent)
    mutated = []
    for k, (lo, hi, kind, log_scale) in GENE_SPEC.items():
        if rng.random() >= rate:
            continue
        cur = float(child[k])
        if log_scale:
            span = math.log(hi) - math.log(lo)
            val = math.exp(np.clip(math.log(max(cur, lo)) + rng.normal(0.0, scale * span), math.log(lo), math.log(hi)))
        else:
            span = hi - lo
            val = float(np.clip(cur + rng.normal(0.0, scale * span), lo, hi))
        new_v = int(round(val)) if kind == "int" else float(val)
        if new_v != child[k]:
            child[k] = new_v
            mutated.append(k)
    if not mutated:
        k = str(rng.choice(GENE_KEYS))
        lo, hi, kind, log_scale = GENE_SPEC[k]
        cur = float(child[k])
        if log_scale:
            span = math.log(hi) - math.log(lo)
            val = math.exp(np.clip(math.log(max(cur, lo)) + rng.normal(0.0, 0.25 * span), math.log(lo), math.log(hi)))
        else:
            step = max(1.0, 0.2 * (hi - lo)) if kind == "int" else 0.2 * (hi - lo)
            val = float(np.clip(cur + rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.0) * step, lo, hi))
        child[k] = int(round(val)) if kind == "int" else float(val)
        mutated.append(k)
    return sanitize_genome(child), mutated


def crossover_genomes(a: dict, b: dict, rng: np.random.Generator) -> dict:
    child = dict(DEFAULT_GENOME)
    for k, (lo, hi, kind, _) in GENE_SPEC.items():
        if rng.random() < 0.5:
            child[k] = a[k]
        elif rng.random() < 0.5:
            child[k] = b[k]
        else:
            alpha = float(rng.uniform(0.25, 0.75))
            val = alpha * float(a[k]) + (1.0 - alpha) * float(b[k])
            child[k] = int(round(val)) if kind == "int" else float(val)
    return sanitize_genome(child)


def _normalized_vector(genome: dict) -> np.ndarray:
    vec = []
    for k, (lo, hi, _, log_scale) in GENE_SPEC.items():
        v = float(genome[k])
        if log_scale:
            vec.append((math.log(max(v, lo)) - math.log(lo)) / (math.log(hi) - math.log(lo)))
        else:
            vec.append((v - lo) / max(1e-9, hi - lo))
    return np.asarray(vec, dtype=float)


def population_diversity(genomes: list[dict]) -> float:
    """Mean pairwise normalized Euclidean genomic distance across population."""
    if len(genomes) < 2:
        return 0.0
    mat = np.stack([_normalized_vector(g) for g in genomes])
    diffs = mat[:, None, :] - mat[None, :, :]
    dists = np.sqrt(np.mean(diffs * diffs, axis=-1))
    iu = np.triu_indices(len(genomes), k=1)
    return float(np.mean(dists[iu]))


def compute_fitness(b_metrics: list[dict], a_metrics: list[dict], d_metrics: list[dict],
                    e_metrics: list[dict], cfg: dict) -> tuple[float, dict]:
    """Compute normalized multi-component fitness and Pareto objective triad."""
    budget = float(cfg["reach_budget"])
    reach_scores, eff_scores, maint_scores, comfort_scores = [], [], [], []
    econ_scores, spike_scores, op_scores, size_scores = [], [], [], []
    for m in b_metrics:
        entry = m.get("time_to_target")
        reach_scores.append(max(0.0, 1.0 - (entry - 1.0) / budget) if entry is not None else 0.0)
        eff_scores.append(max(0.0, 1.0 - m.get("active_to_target", budget) / budget) if entry is not None else 0.0)
        maint_scores.append(float(m.get("maintenance", 0.0)))
        comfort_scores.append(1.0 / (1.0 + float(m.get("cumulative_discomfort", 40000.0)) / 4000.0))
        econ_scores.append(max(0.0, 1.0 - float(m.get("unnecessary_actions", 0.0)) / 20.0))
        spike_scores.append(1.0 / (1.0 + float(m.get("spikes", 0.0)) / 2500.0))
        op_scores.append(1.0 / (1.0 + float(m.get("ops", 0.0)) / 15000.0))
        neurons = float(m.get("neurons", 164.0))
        conns = float(m.get("connections", 1500.0))
        size_scores.append(1.0 / (1.0 + 0.5 * (neurons / 164.0 + conns / 1500.0)))

    few_shot_vals = [0.5 * float(m.get("accuracy", 0.0)) + 0.5 * float(m.get("qualified_recall", 0.0)) for m in a_metrics]
    ret_vals = [0.5 * float(m.get("accuracy", 0.0)) + 0.5 * float(m.get("qualified_recall", 0.0)) for m in d_metrics]
    adapt_vals = []
    for m in e_metrics:
        acc = float(m.get("accuracy", 0.0))
        unaff = float(m.get("unaffected_accuracy", 0.0))
        if m.get("censored", 1) or m.get("adaptation_steps") is None:
            speed = 0.0
        else:
            steps = float(m["adaptation_steps"])
            budget_e = max(1.0, float(m.get("corrective_budget", 8)))
            speed = max(0.0, 1.0 - max(0.0, steps - 2.0) / budget_e)
        adapt_vals.append(0.4 * acc + 0.3 * unaff + 0.3 * speed)

    components = {
        "reach_speed": float(np.mean(reach_scores)) if reach_scores else 0.0,
        "active_efficiency": float(np.mean(eff_scores)) if eff_scores else 0.0,
        "few_shot": float(np.mean(few_shot_vals)) if few_shot_vals else 0.0,
        "maintenance": float(np.mean(maint_scores)) if maint_scores else 0.0,
        "comfort": float(np.mean(comfort_scores)) if comfort_scores else 0.0,
        "economy": float(np.mean(econ_scores)) if econ_scores else 0.0,
        "retention": float(np.mean(ret_vals)) if ret_vals else 0.0,
        "adaptation": float(np.mean(adapt_vals)) if adapt_vals else 0.0,
        "spike_cost": float(np.mean(spike_scores)) if spike_scores else 0.0,
        "operation_cost": float(np.mean(op_scores)) if op_scores else 0.0,
        "size": float(np.mean(size_scores)) if size_scores else 0.0,
    }
    weights = cfg["fitness_weights"]
    total = float(sum(float(weights[k]) * components[k] for k in weights))
    # High-level Pareto objective triad for interpretability and nondominated preservation.
    components["obj_control"] = float(
        (weights["reach_speed"] * components["reach_speed"]
         + weights["active_efficiency"] * components["active_efficiency"]
         + weights["maintenance"] * components["maintenance"]
         + weights["comfort"] * components["comfort"]
         + weights["economy"] * components["economy"])
        / (weights["reach_speed"] + weights["active_efficiency"] + weights["maintenance"]
           + weights["comfort"] + weights["economy"])
    )
    components["obj_memory"] = float(
        (weights["few_shot"] * components["few_shot"]
         + weights["retention"] * components["retention"]
         + weights["adaptation"] * components["adaptation"])
        / (weights["few_shot"] + weights["retention"] + weights["adaptation"])
    )
    components["obj_efficiency"] = float(
        (weights["spike_cost"] * components["spike_cost"]
         + weights["operation_cost"] * components["operation_cost"]
         + weights["size"] * components["size"])
        / (weights["spike_cost"] + weights["operation_cost"] + weights["size"])
    )
    return total, components


def pareto_front_indices(objectives: list[tuple[float, float, float]]) -> set[int]:
    """Return indices of Pareto-nondominated individuals (maximizing all objectives)."""
    n = len(objectives)
    front = set()
    for i in range(n):
        oi = objectives[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            oj = objectives[j]
            if all(oj[k] >= oi[k] for k in range(3)) and any(oj[k] > oi[k] for k in range(3)):
                dominated = True
                break
        if not dominated:
            front.add(i)
    return front


def _run_tasks(tasks: list[dict], workers: int) -> list[dict]:
    if not tasks:
        return []
    if workers <= 1 or len(tasks) <= 2:
        return [evaluate(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate, tasks, chunksize=max(1, len(tasks) // (workers * 2))))


def _insert_episodes(db, rows: list[dict]) -> None:
    if not rows:
        return
    cols = ("id", "phase", "experiment", "model", "seed", "level", "agent_seed",
            "group_id", "gen", "individual", "genome", "flags", "room_config",
            "metrics", "artifact", "seconds")
    sql = "INSERT OR REPLACE INTO episodes VALUES(" + ",".join("?" for _ in cols) + ")"
    db.executemany(sql, [tuple(r[c] for c in cols) for r in rows])


def _initial_population(pop_size: int, rng: np.random.Generator, rate: float) -> list[dict]:
    entries = [{"id": "g0000_i000", "genome": sanitize_genome(DEFAULT_GENOME),
                "parents": [], "mutation": ["default_seed"]}]
    for i in range(1, pop_size):
        if i < max(2, pop_size // 2):
            g, muts = mutate_genome(DEFAULT_GENOME, rng, rate=min(0.65, rate * 2.0), scale=0.28)
            entries.append({"id": f"g0000_i{i:03d}", "genome": g, "parents": ["default_seed"], "mutation": muts})
        else:
            entries.append({"id": f"g0000_i{i:03d}", "genome": random_genome(rng),
                            "parents": [], "mutation": ["random_init"]})
    return entries


def _validate_candidate(root: Path, cfg: dict, gen: int, indiv_id: str, genome: dict, workers: int) -> tuple[dict, list[dict]]:
    """Evaluate a generation champion on the held-out selection-validation split."""
    reps = int(cfg.get("validation_reps", 4))
    tasks = []
    for r in range(reps):
        seed = derive("val", "B", gen, r)
        tasks.append(task(root, cfg, "validation", "B", "evolved", seed, group=r, level=0,
                          genome=genome, individual=indiv_id, gen=gen,
                          agent_seed=derive("val_brain", gen, r)))
    for r in range(reps):
        tasks.append(task(root, cfg, "validation", "A", "evolved", derive("val", "A1", gen, r),
                          group=r, level=1, genome=genome, individual=indiv_id, gen=gen,
                          agent_seed=derive("val_brain", "A1", gen, r)))
        tasks.append(task(root, cfg, "validation", "A", "evolved", derive("val", "A2", gen, r),
                          group=r, level=2, genome=genome, individual=indiv_id, gen=gen,
                          agent_seed=derive("val_brain", "A2", gen, r)))
        tasks.append(task(root, cfg, "validation", "D", "evolved", derive("val", "D100", gen, r),
                          group=r, level=100, genome=genome, individual=indiv_id, gen=gen,
                          agent_seed=derive("val_brain", "D100", gen, r)))
        tasks.append(task(root, cfg, "validation", "E", "evolved", derive("val", "E8", gen, r),
                          group=r, level=8, genome=genome, individual=indiv_id, gen=gen,
                          agent_seed=derive("val_brain", "E8", gen, r)))
    rows = _run_tasks(tasks, workers)
    by_exp = {"B": [], "A": [], "D": [], "E": []}
    for row in rows:
        by_exp[row["experiment"]].append(json.loads(row["metrics"]))
    fit, comps = compute_fitness(by_exp["B"], by_exp["A"], by_exp["D"], by_exp["E"], cfg)
    b_succ = float(np.mean([m["success"] for m in by_exp["B"]]))
    a_acc = float(np.mean([m["accuracy"] for m in by_exp["A"]]))
    d_acc = float(np.mean([m["accuracy"] for m in by_exp["D"]]))
    e_acc = float(np.mean([m["accuracy"] for m in by_exp["E"]]))
    meets = (
        b_succ >= float(cfg["success_threshold"])
        and a_acc >= float(cfg["recall_threshold"])
        and d_acc >= float(cfg["retention_threshold"])
    )
    # Pick the best B-episode artifact to export its trained network state for checkpoint loading.
    b_rows = [r for r in rows if r["experiment"] == "B"]
    best_b = max(b_rows, key=lambda r: (json.loads(r["metrics"])["success"], json.loads(r["metrics"])["maintenance"]))
    summary = dict(
        fitness=fit, components=comps, b_success=b_succ, a_recall=a_acc, d_retention=d_acc,
        e_adaptation=e_acc, meets_criteria=bool(meets), best_b_artifact=best_b["artifact"],
    )
    return summary, rows


def run_evolution(root: Path, cfg: dict, resume: bool = False) -> dict:
    """Run (or resume) generational evolutionary search with per-generation checkpoints."""
    root = Path(root)
    workers = int(cfg.get("workers", 4))
    pop_size = int(cfg["population"])
    max_gens = int(cfg["generations"])
    indiv_budget = int(cfg.get("individual_budget", pop_size * max_gens))
    mutation_rate = float(cfg.get("mutation", 0.22))
    min_gens = int(cfg.get("min_generations", 1))
    max_seconds = float(cfg.get("max_search_seconds", 1800.0))

    rng = np.random.default_rng(int(cfg["seed"]))
    start_gen = 0
    evaluated_total = 0
    champion = None
    population = None
    stopped_reason = None

    checkpoints = sorted((root / "checkpoints").glob("gen_*.json"))
    if resume and checkpoints:
        latest = json.loads(checkpoints[-1].read_text())
        start_gen = int(latest["gen"]) + 1
        evaluated_total = int(latest.get("individuals_evaluated", start_gen * pop_size))
        champion = latest.get("champion")
        population = latest.get("next_population")
        rng.bit_generator.state = latest["rng_state"]
        stopped_reason = latest.get("stopped_reason")
        if stopped_reason and start_gen < max_gens and evaluated_total < indiv_budget:
            # Allow explicit resume past a prior soft stop only if caller raised limits.
            stopped_reason = None

    if population is None:
        population = _initial_population(pop_size, rng, mutation_rate)

    t_wall0 = time.perf_counter()
    for gen in range(start_gen, max_gens):
        if evaluated_total + pop_size > indiv_budget:
            stopped_reason = f"individual_budget_reached ({evaluated_total}/{indiv_budget})"
            break
        if (time.perf_counter() - t_wall0) >= max_seconds:
            stopped_reason = f"runtime_budget_reached ({time.perf_counter() - t_wall0:.1f}s)"
            break

        gen_t0 = time.perf_counter()
        # Shared generation rooms pair all individuals fairly within each generation.
        train_reps = int(cfg.get("train_reps", 2))
        b_seeds = [derive("sel", "B", gen, r) for r in range(train_reps)]
        a1_seed = derive("sel", "A1", gen)
        a2_seed = derive("sel", "A2", gen)
        d_seed = derive("sel", "D100", gen)
        e_seed = derive("sel", "E8", gen)

        tasks = []
        for idx, entry in enumerate(population):
            indiv_id = entry["id"]
            g = sanitize_genome(entry["genome"])
            entry["genome"] = g
            for r, s in enumerate(b_seeds):
                tasks.append(task(root, cfg, "selection", "B", "evolved", s, group=r, level=0,
                                  genome=g, individual=indiv_id, gen=gen,
                                  agent_seed=derive("sel_brain", gen, idx, "B", r)))
            tasks.append(task(root, cfg, "selection", "A", "evolved", a1_seed, group=0, level=1,
                              genome=g, individual=indiv_id, gen=gen,
                              agent_seed=derive("sel_brain", gen, idx, "A1")))
            tasks.append(task(root, cfg, "selection", "A", "evolved", a2_seed, group=1, level=2,
                              genome=g, individual=indiv_id, gen=gen,
                              agent_seed=derive("sel_brain", gen, idx, "A2")))
            tasks.append(task(root, cfg, "selection", "D", "evolved", d_seed, group=0, level=100,
                              genome=g, individual=indiv_id, gen=gen,
                              agent_seed=derive("sel_brain", gen, idx, "D100")))
            tasks.append(task(root, cfg, "selection", "E", "evolved", e_seed, group=0, level=8,
                              genome=g, individual=indiv_id, gen=gen,
                              agent_seed=derive("sel_brain", gen, idx, "E8")))

        ep_rows = _run_tasks(tasks, workers)
        by_ind = {e["id"]: {"B": [], "A": [], "D": [], "E": [], "seconds": 0.0} for e in population}
        for row in ep_rows:
            slot = by_ind[row["individual"]]
            slot[row["experiment"]].append(json.loads(row["metrics"]))
            slot["seconds"] += float(row["seconds"])

        scored = []
        triads = []
        for entry in population:
            slot = by_ind[entry["id"]]
            fit, comps = compute_fitness(slot["B"], slot["A"], slot["D"], slot["E"], cfg)
            triads.append((comps["obj_control"], comps["obj_memory"], comps["obj_efficiency"]))
            scored.append((entry, fit, comps, slot["seconds"]))

        pareto = pareto_front_indices(triads)
        for idx, (_, _, comps, _) in enumerate(scored):
            comps["pareto_front"] = idx in pareto

        order = sorted(range(len(scored)), key=lambda i: scored[i][1], reverse=True)
        elite_n = max(2, pop_size // 8)
        elites = set(order[:elite_n])
        # Preserve up to 2 additional diverse Pareto-front architectures.
        pareto_kept = [i for i in order if i in pareto and i not in elites][:2]
        selected_set = elites | set(pareto_kept)

        best_idx = order[0]
        worst_idx = order[-1]
        best_entry, best_fit, _, _ = scored[best_idx]
        worst_entry, worst_fit, _, _ = scored[worst_idx]
        fits = [s[1] for s in scored]
        mean_fit = float(np.mean(fits))
        var_fit = float(np.var(fits))
        div = population_diversity([e["genome"] for e in population])

        # Validate generation leader on the separate selection-validation split.
        val_summary, val_rows = _validate_candidate(root, cfg, gen, best_entry["id"], best_entry["genome"], workers)
        val_score = float(val_summary["fitness"])

        # Copy champion's trained state into checkpoints/ for dashboard & replay loading.
        src_art = root / val_summary["best_b_artifact"]
        src_final = src_art.with_name(src_art.stem + ".final.npz")
        ck_state_rel = f"checkpoints/gen_{gen:04d}_best.npz"
        shutil.copy2(src_final, root / ck_state_rel)

        if champion is None or val_score > float(champion["validation_score"]):
            champion = {
                "id": best_entry["id"],
                "gen": gen,
                "genome": best_entry["genome"],
                "validation_score": val_score,
                "validation_metrics": val_summary,
                "state_path": ck_state_rel,
            }

        evaluated_total += pop_size

        # Build next generation via elitism + Pareto preservation + tournament crossover/mutation.
        next_pop = []
        next_gen = gen + 1
        for k, idx in enumerate(sorted(selected_set, key=lambda i: scored[i][1], reverse=True)):
            src = scored[idx][0]
            tag = "elite" if idx in elites else "pareto"
            next_pop.append({
                "id": f"g{next_gen:04d}_i{k:03d}",
                "genome": sanitize_genome(src["genome"]),
                "parents": [src["id"]],
                "mutation": [tag],
            })
        pool_n = max(4, pop_size // 2)
        pool_ids = order[:pool_n]
        while len(next_pop) < pop_size:
            k = len(next_pop)
            def _tourn():
                cand = rng.choice(pool_ids, size=min(3, len(pool_ids)), replace=False)
                return int(max(cand, key=lambda i: scored[i][1]))
            p1 = _tourn()
            if rng.random() < 0.10:
                g_child = random_genome(rng)
                parents, muts = [], ["immigrant"]
            elif rng.random() < 0.45:
                p2 = _tourn()
                base = crossover_genomes(scored[p1][0]["genome"], scored[p2][0]["genome"], rng)
                g_child, muts = mutate_genome(base, rng, rate=mutation_rate)
                parents = [scored[p1][0]["id"], scored[p2][0]["id"]]
                muts = ["crossover", *muts]
            else:
                g_child, muts = mutate_genome(scored[p1][0]["genome"], rng, rate=mutation_rate)
                parents = [scored[p1][0]["id"]]
            next_pop.append({
                "id": f"g{next_gen:04d}_i{k:03d}",
                "genome": g_child,
                "parents": parents,
                "mutation": muts,
            })

        gen_sec = time.perf_counter() - gen_t0
        ck_rel = f"checkpoints/gen_{gen:04d}.json"

        # Check stopping conditions after saving this generation's checkpoint.
        if (gen + 1) >= min_gens and val_summary["meets_criteria"]:
            stopped_reason = f"validation_criteria_met_at_gen_{gen}"
        elif (gen + 1) >= max_gens:
            stopped_reason = f"max_generations_reached ({max_gens})"
        elif evaluated_total + pop_size > indiv_budget:
            stopped_reason = f"individual_budget_reached ({evaluated_total}/{indiv_budget})"

        ck_payload = {
            "gen": gen,
            "best_id": best_entry["id"],
            "best_genome": best_entry["genome"],
            "best_state": ck_state_rel,
            "fitness_best": best_fit,
            "fitness_mean": mean_fit,
            "fitness_worst": worst_fit,
            "diversity": div,
            "validation": val_summary,
            "champion": champion,
            "individuals_evaluated": evaluated_total,
            "next_population": next_pop,
            "rng_state": rng.bit_generator.state,
            "stopped_reason": stopped_reason,
        }
        atomic_json(root / ck_rel, ck_payload)

        with contextlib.closing(connect(root)) as db:
            _insert_episodes(db, ep_rows)
            _insert_episodes(db, val_rows)
            ind_rows = []
            for idx, (entry, fit, comps, sec) in enumerate(scored):
                sel_tag = "elite" if idx in elites else ("pareto" if idx in selected_set else "discarded")
                ind_rows.append((
                    entry["id"], gen, dump(entry["parents"]), dump(entry["genome"]),
                    dump(entry["mutation"]), fit, dump(comps), sel_tag, sec,
                ))
            db.executemany(
                "INSERT OR REPLACE INTO individuals VALUES(?,?,?,?,?,?,?,?,?)",
                ind_rows,
            )
            db.execute(
                "INSERT OR REPLACE INTO generations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (gen, pop_size, mean_fit, best_fit, worst_fit, var_fit, div, gen_sec,
                 dump(champion), val_score, best_entry["id"], worst_entry["id"], ck_rel),
            )
            db.commit()

        print(
            f"[gen {gen:02d}] mean={mean_fit:.4f} best={best_fit:.4f} val={val_score:.4f} "
            f"(B={val_summary['b_success']:.2f} A={val_summary['a_recall']:.2f} "
            f"D100={val_summary['d_retention']:.2f} E={val_summary['e_adaptation']:.2f}) "
            f"div={div:.3f} {gen_sec:.1f}s",
            flush=True,
        )

        population = next_pop
        if stopped_reason is not None:
            break

    if champion is None:
        champion = {
            "id": "default",
            "gen": -1,
            "genome": sanitize_genome(DEFAULT_GENOME),
            "validation_score": 0.0,
            "validation_metrics": {},
            "state_path": "",
        }
    return {
        "champion": champion,
        "individuals_evaluated": evaluated_total,
        "stopped_reason": stopped_reason or "completed",
    }
