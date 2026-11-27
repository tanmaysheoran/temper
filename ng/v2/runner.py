"""End-to-end NeuroGenesis V2 study runner: Stages 1-7 + periodic progress reports + graceful shutdown."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..store import ROOT, atomic_json, dump, npz
from .analysis import analyze_emergent_properties
from .baselines import ALL_V2_BASELINES, make_v2_baseline
from .config import DEFAULT_GENOME_V2, FAST_MEMORY_RULES, load_yaml_or_json, sanitize_genome_v2
from .envs import (
    ProceduralRoom,
    derive_seed,
    eval_level2_oneshot,
    eval_level4_delayed_interleaved,
    eval_level5_continuous_generalization,
    eval_level6_contextual_causality,
    eval_level7_compositional,
    eval_level8_continual_and_retention,
    eval_level9_observational_instruction,
    procedural_room_config,
    run_thermal_episode,
)
from .evolution import run_multi_seed_evolution
from .interventions import MANDATORY_INTERVENTIONS, run_single_intervention_battery
from .level0 import run_level0_suite
from .organism import NeuralOrganismV2
from .storage import append_manifest, connect_v2, initialize_v2_run, resource_usage, save_neural_trace
from .v1_audit import audit_v1


def write_progress_report(run_dir: Path, elapsed_s: float, states: list[Any]) -> Path:
    """Write periodic 30-minute markdown + JSON progress snapshot."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    res = resource_usage(run_dir)
    rows = []
    for st in states:
        ch = st.champion or {}
        vm = ch.get("validation_metrics", {})
        rows.append({
            "seed_run": st.seed_run,
            "completed_gens": st.gen,
            "curriculum_level": st.curriculum_level,
            "stagnation_gens": st.stagnation_gens,
            "best_val_fitness": float(ch.get("validation_fitness", 0.0)),
            "best_val_L1": float(vm.get("l1_success", 0.0)),
            "best_val_L2": float(vm.get("l2_oneshot", 0.0)),
            "best_val_L4": float(vm.get("l4_delayed_interleaved", 0.0)),
            "best_val_L5": float(vm.get("l5_continuous", 0.0)),
            "best_val_L8_ret": float(vm.get("l8_retention", 0.0)),
            "map_elites_niches": len(st.map_elites),
            "champ_id": ch.get("id", ""),
        })

    md = [
        f"# NeuroGenesis V2 Periodic Progress Report ({ts} UTC)",
        "",
        f"- **Run ID**: `{run_dir.name}`",
        f"- **Elapsed Wall Time**: `{elapsed_s / 3600.0:.2f} hours` (`{elapsed_s:.0f}s`)",
        f"- **Total Seed-Generations Completed**: `{sum(r['completed_gens'] for r in rows)}`",
        f"- **Resources**: Process RAM `{res['ram_mib']:.1f} MiB`, Host RAM `{res['ram_used_pct']:.1f}%`, Run Disk `{res['run_disk_mib']:.1f} MiB`, Disk Free `{res['disk_free_gib']:.1f} GiB`",
        "",
        "| Seed | Gen | Curriculum | Best Val Fit | Val L1 | Val L2 (1-shot) | Val L4 (Del+Int) | Val L5 (Cont) | Val L8 (Ret) | MAP-Elites | Champion |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['seed_run']} | {r['completed_gens']} | C{r['curriculum_level']} | "
            f"{r['best_val_fitness']:.4f} | {r['best_val_L1']*100:.1f}% | {r['best_val_L2']*100:.1f}% | "
            f"{r['best_val_L4']*100:.1f}% | {r['best_val_L5']*100:.1f}% | {r['best_val_L8_ret']*100:.1f}% | "
            f"{r['map_elites_niches']} | `{r['champ_id']}` |"
        )
    text = "\n".join(md) + "\n"
    out_md = run_dir / "progress" / f"progress_{ts}.md"
    out_md.write_text(text, encoding="utf-8")
    (run_dir / "progress" / "latest.md").write_text(text, encoding="utf-8")
    # Also mirror to reports/v2/latest_progress.md so the dashboard always exposes live progress
    v2_rep = ROOT / "reports" / "v2"
    v2_rep.mkdir(parents=True, exist_ok=True)
    (v2_rep / "latest_progress.md").write_text(text, encoding="utf-8")

    with contextlib.closing(connect_v2(run_dir)) as db:
        db.execute(
            "INSERT INTO progress_reports(timestamp, elapsed_seconds, summary_json, report_path) VALUES(?,?,?,?)",
            (time.time(), float(elapsed_s), dump({"resources": res, "seeds": rows}), str(out_md.relative_to(run_dir))),
        )
        db.commit()
    print(f"[progress-report] wrote {out_md} (elapsed={elapsed_s/60:.1f}m)", flush=True)
    return out_md


def _eval_baseline_worker(payload: dict[str, Any]) -> dict[str, Any]:
    model = payload["model"]
    regime = payload["regime"]  # 'cold_start' or 'extended_learning'
    split = payload["split"]
    n_l1 = int(payload["n_l1"])
    n_probes = int(payload["n_probes"])
    v2_genome = payload["v2_genome"]
    v1_genome = payload["v1_genome"]

    t0 = time.perf_counter()
    l1_s, l1_m, l1_e, ops_l, spk_l, par_l = [], [], [], [], [], []
    for s in range(n_l1):
        cfg = procedural_room_config(split, 1, s)
        ag = make_v2_baseline(model, derive_seed(split, "base_ag", model, s), n_actions=5,
                              v2_genome=v2_genome, v1_genome=v1_genome, mapping=np.asarray(cfg["mapping"]))
        if regime == "extended_learning":
            # Give RL/gradient baselines 12 training episodes in the same room before scored test episode!
            for tr in range(12):
                r_tr = ProceduralRoom(derive_seed(split, "base_ext", s, tr), cfg)
                ag.reset_episode()
                run_thermal_episode(ag, r_tr, reach_budget=64, window=32)
            ag.reset_episode()
        room = ProceduralRoom(derive_seed(split, "base_rm", s), cfg)
        m, _ = run_thermal_episode(ag, room, reach_budget=64, window=32)
        l1_s.append(m["success"])
        l1_m.append(m["maintenance"])
        l1_e.append(m["time_to_target"] if m["time_to_target"] is not None else 64)
        ops_l.append(m.get("ops", 0))
        spk_l.append(m.get("spikes", 0))
        par_l.append(m.get("trainable_parameters", 0))

    # Probes on L2 (1-shot), L3 (multi-room), L4 (delayed+interleaved), L5 (continuous), L6 (context), L7 (comp), L8 (continual), L9 (inst)
    l2_1, l3_s, l4_ac, l5_ac, l6_ac, l7_ac, l8_c, l8_r, l9_ac = [], [], [], [], [], [], [], [], []
    for s in range(n_probes):
        a_seed = derive_seed(split, "base_p_ag", model, s)
        c3 = procedural_room_config(split, 3, s)
        ag3 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome, mapping=np.asarray(c3["mapping"]))
        m3, _ = run_thermal_episode(ag3, ProceduralRoom(derive_seed(split, "base_L3", s), c3))
        l3_s.append(m3["success"])

        if model not in ("random", "oracle"):
            ag2 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome)
            l2_1.append(eval_level2_oneshot(ag2, split, s, demos=1)["qualified_recall"])
            ag4 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome)
            l4_ac.append(eval_level4_delayed_interleaved(ag4, split, s, delay=3, interleaved=True)["ac_choice_accuracy"])
            ag5 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome)
            l5_ac.append(eval_level5_continuous_generalization(ag5, split, s)["zero_shot_continuous_ac_choice"])
            ag6 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome)
            l6_ac.append(eval_level6_contextual_causality(ag6, split, s)["both_contexts_correct"])
            ag7 = make_v2_baseline(model, a_seed, 6, v2_genome=v2_genome, v1_genome=v1_genome)
            l7_ac.append(eval_level7_compositional(ag7, split, s, "power_ac")["accuracy"])
            ag8 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome)
            m8 = eval_level8_continual_and_retention(ag8, split, s, n_rooms=5, distractors=100)
            l8_c.append(m8["after_continual_accuracy"])
            l8_r.append(m8["retention_after_distractors"])
            ag9 = make_v2_baseline(model, a_seed, 5, v2_genome=v2_genome, v1_genome=v1_genome)
            l9_ac.append(eval_level9_observational_instruction(ag9, split, s)["instruction_action_accuracy"])

    return {
        "model": model,
        "regime": regime,
        "seeds": n_l1,
        "metrics": {
            "L1_success": float(np.mean(l1_s)),
            "L1_success_se": float(np.std(l1_s) / np.sqrt(max(1, len(l1_s)))),
            "L1_maintenance": float(np.mean(l1_m)),
            "L1_entry_ticks": float(np.mean(l1_e)),
            "L2_oneshot": float(np.mean(l2_1)) if l2_1 else None,
            "L3_multiroom": float(np.mean(l3_s)),
            "L4_delayed_interleaved": float(np.mean(l4_ac)) if l4_ac else None,
            "L5_continuous": float(np.mean(l5_ac)) if l5_ac else None,
            "L6_contextual": float(np.mean(l6_ac)) if l6_ac else None,
            "L7_compositional": float(np.mean(l7_ac)) if l7_ac else None,
            "L8_continual": float(np.mean(l8_c)) if l8_c else None,
            "L8_retention_100": float(np.mean(l8_r)) if l8_r else None,
            "L9_instruction": float(np.mean(l9_ac)) if l9_ac else None,
            "mean_ops": float(np.mean(ops_l)),
            "mean_spikes": float(np.mean(spk_l)),
            "parameters": float(np.mean(par_l)),
            "seconds": time.perf_counter() - t0,
        },
    }


def _eval_intervention_worker(payload: dict[str, Any]) -> dict[str, Any]:
    return run_single_intervention_battery(
        payload["genome"], payload["name"], payload["flags"], payload["mode"],
        split=payload["split"], seeds=payload["seeds"],
    )


def _eval_champion_chunk_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a chunk of locked held-out episodes for the selected champion (scales cleanly to 1,000+ eps)."""
    genome = sanitize_genome_v2(payload["genome"])
    split = payload["split"]
    level = int(payload["level"])
    indices = payload["indices"]
    out = []
    for idx in indices:
        aseed = derive_seed(split, "champ_final_ag", level, idx)
        if level in (1, 3, 4):
            cfg = procedural_room_config(split, level, idx)
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m, _ = run_thermal_episode(org, ProceduralRoom(derive_seed(split, "champ_final_rm", level, idx), cfg))
            out.append({"idx": idx, "success": m["success"], "maintenance": m["maintenance"],
                        "entry": m["time_to_target"], "spikes": m["spikes"], "ops": m["ops"], "discomfort": m["cumulative_discomfort"]})
        elif level == 2:
            demos = [0, 1, 2, 5, 10][idx % 5]
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m = eval_level2_oneshot(org, split, idx, demos=demos)
            out.append({"idx": idx, **m})
        elif level == 40:  # Level 4 delayed + interleaved probe
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m = eval_level4_delayed_interleaved(org, split, idx, delay=1 + (idx % 4), interleaved=True)
            out.append({"idx": idx, **m})
        elif level == 5:
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m = eval_level5_continuous_generalization(org, split, idx)
            out.append({"idx": idx, **m})
        elif level == 6:
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m = eval_level6_contextual_causality(org, split, idx)
            out.append({"idx": idx, **m})
        elif level == 7:
            kind = ("power_ac", "vent_ac", "heater_off_ac")[idx % 3]
            org = NeuralOrganismV2(genome, aseed, n_actions=6 if kind != "heater_off_ac" else 5)
            m = eval_level7_compositional(org, split, idx, kind)
            out.append({"idx": idx, **m})
        elif level == 8:
            dist = [10, 100, 500, 1000][idx % 4]
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m = eval_level8_continual_and_retention(org, split, idx, n_rooms=5, distractors=dist)
            out.append({"idx": idx, **m})
        elif level == 9:
            org = NeuralOrganismV2(genome, aseed, n_actions=5)
            m = eval_level9_observational_instruction(org, split, idx)
            out.append({"idx": idx, **m})
    return {"level": level, "rows": out}


def run_inheritance_study(genome: dict[str, Any], split: str = "test_locked", seeds: int = 24) -> list[dict[str, Any]]:
    """Evaluate all 4 inheritance conditions (Section 13):
      1. arch_only (default: fresh weights)
      2. arch_plus_init_weights (same pre-learning random weight draw)
      3. arch_plus_lifetime_weights (Lamarckian: lifetime learned fast+slow+spiking weights)
      4. arch_plus_semantic_only (consolidated slow semantic weights kept, episodic fast memory reset)
    """
    # Train a donor parent on a development room + multi-room experience with replay
    donor_init = NeuralOrganismV2(genome, derive_seed("development", "donor_init", 0), n_actions=5)
    init_state = donor_init.state()

    donor_trained = NeuralOrganismV2(genome, derive_seed("development", "donor_init", 0), n_actions=5)
    donor_trained.restore(init_state)
    for k in range(3):
        rm = ProceduralRoom(derive_seed("development", "donor_rm", k), procedural_room_config("development", 1, k))
        donor_trained.reset_episode()
        run_thermal_episode(donor_trained, rm)
        donor_trained.memory.offline_replay(steps=6)
    lifetime_state = donor_trained.state()

    donor_sem = NeuralOrganismV2(genome, derive_seed("development", "donor_init", 0), n_actions=5)
    donor_sem.restore(lifetime_state)
    donor_sem.memory.reset_episodic_keep_semantic()
    semantic_state = donor_sem.state()

    conditions = (
        ("arch_only", None),
        ("arch_plus_init_weights", init_state),
        ("arch_plus_lifetime_weights", lifetime_state),
        ("arch_plus_semantic_only", semantic_state),
    )
    results = []
    for cond, st in conditions:
        l1_s, l1_m, l2_r = [], [], []
        for s in range(seeds):
            cfg = procedural_room_config(split, 1, 8000 + s)
            org = NeuralOrganismV2(genome, derive_seed(split, "inh_ag", s), n_actions=5)
            if st is not None:
                org.restore(st)
                org.reset_episode()
            m, _ = run_thermal_episode(org, ProceduralRoom(derive_seed(split, "inh_rm", s), cfg))
            l1_s.append(m["success"])
            l1_m.append(m["maintenance"])
            org2 = NeuralOrganismV2(genome, derive_seed(split, "inh_ag2", s), n_actions=5)
            if st is not None:
                org2.restore(st)
                org2.reset_episode()
            l2_r.append(eval_level2_oneshot(org2, split, 8000 + s, demos=1)["qualified_recall"])
        results.append({
            "condition": cond,
            "seeds": seeds,
            "L1_success": float(np.mean(l1_s)),
            "L1_maintenance": float(np.mean(l1_m)),
            "L2_oneshot_recall": float(np.mean(l2_r)),
        })
    return results


def run_stage6_final_evaluation(run_dir: Path, cfg: dict[str, Any], evo_summary: dict[str, Any], v1_audit: dict[str, Any]) -> dict[str, Any]:
    """Stage 6: Locked held-out evaluation (`test_locked`), 18 baselines, 22 causal interventions, 4 inheritance conditions, & emergent analysis."""
    t0 = time.perf_counter()
    workers = int(cfg.get("workers", 4))
    champ = evo_summary["overall_champion"]
    champ_g = sanitize_genome_v2(champ["genome"])
    v1_champ_g = v1_audit.get("archive_summary", {}).get("champion_genome") or None

    # Final locked held-out episode counts (defaults to 1,000+ total held-out episodes for full/overnight runs!)
    final_l1_eps = int(cfg.get("final_l1_episodes", 300))
    final_l3_eps = int(cfg.get("final_l3_episodes", 200))
    final_l2_eps = int(cfg.get("final_l2_episodes", 150))  # 30 per shot level (0,1,2,5,10)
    final_l4_eps = int(cfg.get("final_l4_episodes", 120))
    final_l5_eps = int(cfg.get("final_l5_episodes", 80))
    final_l6_eps = int(cfg.get("final_l6_episodes", 60))
    final_l7_eps = int(cfg.get("final_l7_episodes", 60))
    final_l8_eps = int(cfg.get("final_l8_episodes", 40))   # 10 each at 10/100/500/1000 distractors
    final_l9_eps = int(cfg.get("final_l9_episodes", 40))
    base_l1_eps = int(cfg.get("baseline_l1_episodes", 40))
    base_probe_eps = int(cfg.get("baseline_probe_episodes", 15))
    intv_seeds = int(cfg.get("intervention_seeds", 24))

    print(f"[Stage 6] Running locked held-out evaluation on champion {champ['id']} (val={champ['validation_fitness']:.4f})...", flush=True)

    # 1. Champion locked held-out suite across Levels 1-9 (1,050 episodes in full/overnight config!)
    chunk_tasks = []
    for lvl, count in (
        (1, final_l1_eps), (3, final_l3_eps), (2, final_l2_eps), (40, final_l4_eps),
        (5, final_l5_eps), (6, final_l6_eps), (7, final_l7_eps), (8, final_l8_eps), (9, final_l9_eps),
    ):
        step = max(1, count // max(1, workers * 2))
        for start in range(0, count, step):
            chunk_tasks.append({
                "genome": champ_g, "split": "test_locked", "level": lvl,
                "indices": list(range(start, min(count, start + step))),
            })

    with ProcessPoolExecutor(max_workers=workers) as pool:
        chunk_res = list(pool.map(_eval_champion_chunk_worker, chunk_tasks))

    by_lvl: dict[int, list[dict]] = {}
    for cr in chunk_res:
        by_lvl.setdefault(cr["level"], []).extend(cr["rows"])
    total_held_out_eps = sum(len(v) for v in by_lvl.values())
    print(f"[Stage 6] Champion locked held-out suite complete: {total_held_out_eps} episodes.", flush=True)

    # 2. All 18 baselines (cold-start + extended-learning for RL & gradient ANNs!)
    base_tasks = []
    for m in ALL_V2_BASELINES:
        base_tasks.append({
            "model": m, "regime": "cold_start", "split": "test_locked",
            "n_l1": base_l1_eps, "n_probes": base_probe_eps,
            "v2_genome": champ_g, "v1_genome": v1_champ_g,
        })
    for m in ("tabular_rl", "online_grad_ann", "recurrent_ann", "mem_augmented_ann"):
        base_tasks.append({
            "model": m, "regime": "extended_learning", "split": "test_locked",
            "n_l1": max(10, base_l1_eps // 2), "n_probes": max(5, base_probe_eps // 2),
            "v2_genome": champ_g, "v1_genome": v1_champ_g,
        })
    with ProcessPoolExecutor(max_workers=workers) as pool:
        base_rows = list(pool.map(_eval_baseline_worker, base_tasks))
    print(f"[Stage 6] All {len(base_rows)} baseline evaluations complete.", flush=True)

    # 3. All 22 mandatory causal interventions + intact
    intv_tasks = [
        {"genome": champ_g, "name": name, "flags": flags, "mode": mode, "split": "test_locked", "seeds": intv_seeds}
        for name, flags, mode in MANDATORY_INTERVENTIONS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        intv_rows = list(pool.map(_eval_intervention_worker, intv_tasks))
    intact = intv_rows[0]
    for r in intv_rows:
        r["delta_L1_pp"] = 100.0 * (r["L1_thermal_success"] - intact["L1_thermal_success"])
        r["delta_L2_pp"] = 100.0 * (r["L2_oneshot_recall"] - intact["L2_oneshot_recall"])
        r["delta_L4_pp"] = 100.0 * (r["L4_delayed_interleaved_ac"] - intact["L4_delayed_interleaved_ac"])
        r["delta_L5_pp"] = 100.0 * (r["L5_continuous_ac"] - intact["L5_continuous_ac"])
    print(f"[Stage 6] All {len(intv_rows)} mandatory causal interventions complete.", flush=True)

    # 4. All 4 inheritance conditions (Section 13)
    inh_rows = run_inheritance_study(champ_g, split="test_locked", seeds=max(12, intv_seeds))

    # 5. Autonomy ladder comparison (Autonomy Level 1 vs 2 vs 3 on matched locked rooms)
    autonomy_rows = []
    for al in (1, 2, 3):
        s_l, m_l, sp_l = [], [], []
        for s in range(max(12, intv_seeds)):
            cfg_r = procedural_room_config("test_locked", 1, 9000 + s)
            org_a = NeuralOrganismV2(champ_g, derive_seed("test_locked", "aut_ag", s), n_actions=5, interventions={"autonomy_level": al})
            mt, _ = run_thermal_episode(org_a, ProceduralRoom(derive_seed("test_locked", "aut_rm", s), cfg_r))
            s_l.append(mt["success"])
            m_l.append(mt["maintenance"])
            sp_l.append(mt["motor_spikes"])
        autonomy_rows.append({
            "autonomy_level": al,
            "L1_success": float(np.mean(s_l)),
            "L1_maintenance": float(np.mean(m_l)),
            "mean_motor_spikes": float(np.mean(sp_l)),
        })

    # 6. Emergent neural properties & exemplar neural traces
    emergent = analyze_emergent_properties(champ_g, seed=2026)
    ex_org = NeuralOrganismV2(champ_g, derive_seed("test_locked", "exemplar_ag", 0), n_actions=5)
    ex_rm = ProceduralRoom(derive_seed("test_locked", "exemplar_rm", 0), procedural_room_config("test_locked", 1, 0))
    ex_m, ex_traj = run_thermal_episode(ex_org, ex_rm, record_traces=True)
    save_neural_trace(run_dir, "final_champion_exemplar", ex_traj["traces"], {"mapping": ex_traj["mapping"]})
    npz(run_dir / "checkpoints" / "overall_champion_final.npz", ex_org.state())

    # Persist all Stage 6 results to SQLite + JSON
    stage6 = {
        "total_held_out_episodes": total_held_out_eps,
        "champion_locked_results": by_lvl,
        "baselines": base_rows,
        "interventions": intv_rows,
        "inheritance": inh_rows,
        "autonomy_ladder": autonomy_rows,
        "emergent_analysis": emergent,
        "seconds": time.perf_counter() - t0,
    }
    atomic_json(run_dir / "stage6_evaluation.json", stage6)
    with contextlib.closing(connect_v2(run_dir)) as db:
        for r in intv_rows:
            db.execute("INSERT OR REPLACE INTO interventions VALUES(?,?,?)", (r["intervention"], r["seeds"], dump(r)))
        for b in base_rows:
            db.execute("INSERT OR REPLACE INTO baselines VALUES(?,?,?,?,?)", (b["model"], b["regime"], "all", b["seeds"], dump(b["metrics"])))
        for inh in inh_rows:
            db.execute("INSERT OR REPLACE INTO inheritance VALUES(?,?,?)", (inh["condition"], inh["seeds"], dump(inh)))
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("stage6_summary", dump({
            "total_held_out_episodes": total_held_out_eps,
            "seconds": stage6["seconds"],
            "autonomy_ladder": autonomy_rows,
        })))
        db.commit()
    print(f"[Stage 6] Finished in {stage6['seconds']:.1f}s.", flush=True)
    return stage6


def run_v2_study(
    config_path: Path | None = None,
    resume_dir: Path | None = None,
    output_root: Path | None = None,
    overrides: dict[str, Any] | None = None,
    skip_report: bool = False,
) -> Path:
    """Execute complete NeuroGenesis V2 study (Stages 1-7) with crash-safe resume & graceful signal handling."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/ng-mpl")

    if resume_dir is not None:
        run_dir = Path(resume_dir).resolve()
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        resuming = True
    else:
        if config_path is None:
            raise ValueError("Provide --config or --resume")
        cfg = load_yaml_or_json(config_path)
        resuming = False

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    if not resuming:
        out_base = Path(output_root) if output_root else (ROOT / "runs")
        tag = cfg.get("run_prefix", "v2")
        run_dir = (out_base / f"{tag}-{uuid.uuid4().hex[:12]}").resolve()
        initialize_v2_run(run_dir, cfg)
    else:
        atomic_json(run_dir / "config.json", cfg)

    # Write PID file for clean status/stop inspection
    (run_dir / "runner.pid").write_text(str(os.getpid()), encoding="utf-8")
    append_manifest(run_dir, {"event": "started" if not resuming else "resumed", "pid": os.getpid()})

    # Graceful SIGTERM / SIGINT handler: save state & finalize cleanly
    stop_flag = {"requested": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"[signal] Received signal {signum}; finalizing cleanly...", flush=True)
        stop_flag["requested"] = True
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _on_signal)

    t_start = time.perf_counter()
    print(f"=== NeuroGenesis V2 Study: {run_dir.name} (PID {os.getpid()}) ===", flush=True)

    # Stage 1: Audit immutable V1 baseline
    v1_audit = audit_v1()
    atomic_json(run_dir / "stage1_v1_audit.json", v1_audit)
    print(f"[Stage 1] V1 audit complete (V1 B={v1_audit.get('reproduction_check', {}).get('v1_archive_100_room_B_success')}, no_fast anomaly verified).", flush=True)

    # Stage 2: Level 0 isolated primitive validation
    l0_res = run_level0_suite(seed=int(cfg.get("seed", 2026)))
    atomic_json(run_dir / "stage2_level0.json", l0_res)
    print(f"[Stage 2] Level 0 neural primitive validation: all_passed={l0_res['all_passed']}.", flush=True)

    with contextlib.closing(connect_v2(run_dir)) as db:
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("v1_audit", dump(v1_audit)))
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("level0", dump(l0_res)))
        db.commit()

    # Stages 3-5: Multi-seed evolutionary search
    try:
        evo_summary = run_multi_seed_evolution(
            run_dir, cfg, resume=resuming, progress_callback=write_progress_report
        )
    except KeyboardInterrupt:
        print("[evolution] Interrupted gracefully; loading latest checkpoint state for summary.", flush=True)
        # Reconstruct summary from checkpoints
        champions = []
        gens_per_seed = {}
        for s_dir in sorted((run_dir / "checkpoints").glob("seed_*")):
            cks = sorted(s_dir.glob("gen_*.json"))
            if cks:
                ck = json.loads(cks[-1].read_text(encoding="utf-8"))
                gens_per_seed[int(ck["seed_run"])] = int(ck["gen"]) + 1
                if ck.get("champion"):
                    champions.append(ck["champion"])
        best_c = max(champions, key=lambda c: float(c.get("validation_fitness", 0.0))) if champions else {
            "id": "default_v2", "seed_run": 0, "gen": -1, "genome": sanitize_genome_v2(DEFAULT_GENOME_V2),
            "validation_fitness": 0.0, "validation_metrics": {}, "state_path": "",
        }
        evo_summary = {
            "stopped_reason": "interrupted_gracefully",
            "elapsed_seconds": time.perf_counter() - t_start,
            "total_individuals_evaluated": sum(gens_per_seed.values()) * int(cfg.get("population", 64)),
            "generations_per_seed": gens_per_seed,
            "seed_champions": champions,
            "overall_champion": best_c,
        }

    atomic_json(run_dir / "evolution_summary.json", evo_summary)
    with contextlib.closing(connect_v2(run_dir)) as db:
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("evolution_summary", dump(evo_summary)))
        db.commit()
    print(f"[Evolution] Done: {evo_summary['stopped_reason']} | gens={evo_summary['generations_per_seed']} | champion={evo_summary['overall_champion']['id']}", flush=True)

    # Stage 6: Locked held-out evaluation (unless explicitly search-only)
    if not cfg.get("search_only", False) and not stop_flag["requested"]:
        run_stage6_final_evaluation(run_dir, cfg, evo_summary, v1_audit)

        # Stage 7: Comprehensive V2 research report (into both reports/v2 and run_dir/report)
        if not skip_report:
            from .report import generate_v2_report
            generate_v2_report(run_dir, ROOT / "reports" / "v2")
            generate_v2_report(run_dir, run_dir / "report")

    total_sec = time.perf_counter() - t_start
    with contextlib.closing(connect_v2(run_dir)) as db:
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("total_seconds", dump(total_sec)))
        db.commit()
    append_manifest(run_dir, {"event": "finished", "total_seconds": total_sec})
    print(f"=== NeuroGenesis V2 Complete: {run_dir} ({total_sec:.1f}s) ===", flush=True)
    return run_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="NeuroGenesis V2 runner")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--skip-report", action="store_true")
    a = p.parse_args()
    run_v2_study(a.config, a.resume, a.output, skip_report=a.skip_report)
