"""Comprehensive unit and integration tests for NeuroGenesis V2."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from ng.dashboard import Lab
from ng.v2.config import DEFAULT_GENOME_V2, FAST_MEMORY_RULES, load_yaml_or_json, sanitize_genome_v2, total_units
from ng.v2.envs import (
    ProceduralRoom,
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
from ng.v2.evolution import compute_fitness_v2, run_multi_seed_evolution
from ng.v2.level0 import run_level0_suite
from ng.v2.organism import NeuralOrganismV2
from ng.v2.parquet_io import verify_parquet_file, write_parquet
from ng.v2.report import generate_v2_report
from ng.v2.runner import run_v2_study
from ng.v2.storage import initialize_v2_run
from ng.v2.v1_audit import audit_v1


def test_yaml_loader_and_parquet_roundtrip(tmp_path):
    cfg = load_yaml_or_json(Path("configs/v2_overnight.yaml"))
    assert cfg["version"] == "v2"
    assert cfg["population"] == 64
    assert cfg["independent_seeds"] == 5
    assert cfg["max_generations"] == 5000
    assert cfg["runtime_budget_hours"] == 8.0
    assert cfg["early_stopping"] is False

    pq = tmp_path / "sample.parquet"
    rows = [{"seed_run": 0, "gen": i, "fitness": 0.5 + 0.05 * i, "tag": f"g{i}"} for i in range(5)]
    write_parquet(pq, rows)
    info = verify_parquet_file(pq)
    assert info["valid"] is True and info["size_bytes"] > 64


def test_default_genome_initial_unit_count():
    g = sanitize_genome_v2(DEFAULT_GENOME_V2)
    assert total_units(g) == 456
    assert len(FAST_MEMORY_RULES) == 6


def test_level0_primitives_and_neural_causality():
    l0 = run_level0_suite(seed=1234)
    assert l0["all_passed"] is True
    assert l0["dynamics"]["lif"]["passed"] is True
    assert l0["dynamics"]["adex"]["passed"] is True
    assert l0["working_memory"]["passed"] is True
    assert l0["eligibility"]["passed"] is True
    assert l0["motor_wta_and_prediction"]["passed"] is True
    assert l0["motor_wta_and_prediction"]["disable_spiking_paralyzed"] == 1.0
    assert l0["motor_wta_and_prediction"]["disconnect_motor_paralyzed"] == 1.0


def test_silent_network_cannot_get_efficiency_fitness():
    silent_m = {
        "l1_success": 0.0, "l1_maintenance": 0.0, "l1_speed": 0.0,
        "l2_oneshot": 0.0, "l3_multiroom": 0.0, "l4_delayed_interleaved": 0.0,
        "l5_continuous": 0.0, "l6_contextual": 0.0, "l7_compositional": 0.0,
        "l8_continual": 0.0, "l8_retention": 0.0,
        "mean_ops": 0.0, "mean_spikes": 0.0, "mean_motor_spikes": 0.0, "total_units": 64.0,
    }
    fit, comps, _ = compute_fitness_v2(silent_m, {})
    assert fit == 0.0
    assert comps["efficiency"] == 0.0
    assert comps["network_size"] == 0.0
    assert comps["autonomy_gate"] == 0.0


def test_no_fast_leakage_bug_is_fixed_in_v2():
    hits_on, hits_off = [], []
    for s in range(10):
        org_on = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=500 + s)
        hits_on.append(eval_level2_oneshot(org_on, "development", s, demos=1)["qualified_recall"])
        org_off = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=500 + s, interventions={"disable_fast_memory": True})
        hits_off.append(eval_level2_oneshot(org_off, "development", s, demos=1)["qualified_recall"])
    assert np.mean(hits_on) >= 0.90
    assert np.mean(hits_off) <= 0.10


def test_v2_state_restore_and_all_curriculum_levels():
    org = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=77)
    rm = ProceduralRoom(88, procedural_room_config("development", 1, 0))
    for _ in range(6):
        b = rm.obs
        a = org.choose(b)
        n, r = rm.step(a)
        org.observe(b, a, n, r)
    snap = org.state()
    clone = NeuralOrganismV2(DEFAULT_GENOME_V2, seed=999)
    clone.restore(snap)
    assert np.allclose(clone.memory.W_fast, org.memory.W_fast)
    assert np.allclose(clone.wm.W, org.wm.W)
    assert clone.choose(rm.obs) == org.choose(rm.obs)

    # Smoke-check Levels 4, 5, 6, 7, 8, 9 execute cleanly with finite outputs
    m4 = eval_level4_delayed_interleaved(NeuralOrganismV2(DEFAULT_GENOME_V2, 11), "development", 0, delay=3, interleaved=True)
    m5 = eval_level5_continuous_generalization(NeuralOrganismV2(DEFAULT_GENOME_V2, 12), "development", 0)
    m6 = eval_level6_contextual_causality(NeuralOrganismV2(DEFAULT_GENOME_V2, 13), "development", 0)
    m7 = eval_level7_compositional(NeuralOrganismV2(DEFAULT_GENOME_V2, 14, n_actions=6), "development", 0, "power_ac")
    m8 = eval_level8_continual_and_retention(NeuralOrganismV2(DEFAULT_GENOME_V2, 15), "development", 0, n_rooms=3, distractors=15)
    m9 = eval_level9_observational_instruction(NeuralOrganismV2(DEFAULT_GENOME_V2, 16), "development", 0)
    assert all(np.isfinite(v) for v in (m4["recall_accuracy"], m5["zero_shot_continuous_ac_choice"], m6["context_accuracy"], m7["accuracy"], m8["after_continual_accuracy"], m9["instruction_action_accuracy"]))


def test_v2_checkpoint_save_resume_and_report(tmp_path):
    run_dir = tmp_path / "v2-resume-test"
    cfg = {
        "version": "v2", "seed": 42, "independent_seeds": 2, "population": 4,
        "max_generations": 1, "runtime_budget_hours": 0.2, "final_eval_reserve_minutes": 0.5,
        "workers": 1, "promising_k": 2, "initial_thermal_eps": 1, "initial_probe_eps": 1,
        "extended_thermal_eps": 0, "extended_probe_eps": 0, "validation_thermal_eps": 1,
        "validation_probe_eps": 1, "reach_budget": 32, "window": 16,
        "trace_every_gens": 1, "state_save_every_gens": 1, "early_stopping": False, "min_disk_free_gib": 0.25,
    }
    initialize_v2_run(run_dir, cfg)
    evo1 = run_multi_seed_evolution(run_dir, cfg, resume=False)
    assert evo1["generations_per_seed"] == {0: 1, 1: 1}
    assert (run_dir / "checkpoints" / "seed_0" / "gen_00000.json").exists()
    assert (run_dir / "checkpoints" / "seed_1" / "gen_00000.json").exists()

    # Resume to 2 generations per seed!
    cfg["max_generations"] = 2
    evo2 = run_multi_seed_evolution(run_dir, cfg, resume=True)
    assert evo2["generations_per_seed"] == {0: 2, 1: 2}
    with sqlite3.connect(run_dir / "study.sqlite") as db:
        n_gen = db.execute("SELECT COUNT(*) FROM generations").fetchone()[0]
        n_ind = db.execute("SELECT COUNT(*) FROM individuals").fetchone()[0]
    assert n_gen == 4
    assert n_ind == 16

    # Dashboard V2 controls & V2 checkpoint loading
    lab = Lab(tmp_path, seed=13, start_worker=False, mode="v2")
    try:
        f0 = lab.frame()
        assert f0["mode"] == "v2"
        f1 = lab.control("step", {})
        assert f1["step"] == 1
        assert len(f1["raster"]) == 1
        f_intv = lab.control("toggle_intervention", {"flag": "disable_working_memory"})
        assert f_intv["v2"]["interventions"]["disable_working_memory"] is True
        lab.control("reset_wm", {})
        lab.control("erase_fast_memory", {})
        lab.control("set_room", {"temp": 38.0, "delay": 2})
        lab.control("demonstrate", {"action": 1, "delta_temp": -1.8})
        lab.control("edit_synapse", {"pop": "wm", "pre": 0, "post": 1, "weight": 0.3})
        arch = lab.archive("v2-resume-test")
        assert arch["version"] == "v2"
        assert "seed_0/gen_00001.json" in arch["checkpoints"]
        loaded = lab.control("load", {"run": "v2-resume-test", "checkpoint": "seed_0/gen_00001.json"})
        assert loaded["mode"] == "v2"
        assert loaded["checkpoint"] == "v2-resume-test/seed_0/gen_00001.json"
    finally:
        lab.close()


def test_v1_audit_integrity():
    res = audit_v1()
    assert res["v1_exists"] is True
    assert res["no_fast_anomaly_audit"]["archive_no_fast_A1_accuracy"] == 1.0
    assert res["no_fast_anomaly_audit"]["control_amnesia_fast_and_slow_off_A1_accuracy"] < 0.50
