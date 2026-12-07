"""Unit tests for evolutionary operators, Pareto ranking, checkpointing, and resume."""
import contextlib
import json
import numpy as np

from ng.evolution import (
    GENE_SPEC,
    crossover_genomes,
    mutate_genome,
    pareto_front_indices,
    population_diversity,
    random_genome,
    run_evolution,
    sanitize_genome,
)
from ng.model import DEFAULT_GENOME
from ng.store import connect, initialize


def test_genome_operators_stay_within_bounds():
    rng = np.random.default_rng(7)
    g1 = random_genome(rng)
    g2 = random_genome(rng)
    child = crossover_genomes(g1, g2, rng)
    mutated, changed = mutate_genome(child, rng, rate=0.5)
    assert len(changed) >= 1
    for g in (g1, g2, child, mutated):
        for k, (lo, hi, kind, _) in GENE_SPEC.items():
            assert lo <= g[k] <= hi
            if kind == "int":
                assert isinstance(g[k], int)
    assert population_diversity([g1, g2, mutated]) > 0.0


def test_pareto_front_identifies_nondominated():
    objs = [
        (0.9, 0.9, 0.5),  # nondominated
        (0.8, 0.8, 0.4),  # dominated by 0
        (0.5, 0.95, 0.9), # nondominated
        (0.5, 0.5, 0.5),  # dominated by 0 and 2
    ]
    assert pareto_front_indices(objs) == {0, 2}


def test_evolution_checkpoint_and_resume(tmp_path):
    cfg = {
        "version": 2, "seed": 99, "population": 4, "generations": 1, "min_generations": 10,
        "individual_budget": 12, "mutation": 0.3, "workers": 1,
        "train_reps": 1, "validation_reps": 1, "test_groups": 2, "episodes_per_group": 1,
        "probe_seeds": 2, "reach_budget": 32, "window": 16,
        "maintenance_threshold": 0.9, "recall_threshold": 0.9,
        "retention_threshold": 0.9, "success_threshold": 0.9,
        "record_every": 0, "chunk": 16, "record_exemplar": False,
        "fitness_weights": {
            "reach_speed": 0.14, "active_efficiency": 0.07, "few_shot": 0.13,
            "maintenance": 0.22, "comfort": 0.12, "economy": 0.04, "retention": 0.09,
            "adaptation": 0.08, "spike_cost": 0.025, "operation_cost": 0.035, "size": 0.05,
        },
    }
    run_dir = tmp_path / "run_resume"
    initialize(run_dir, cfg)
    res1 = run_evolution(run_dir, cfg, resume=False)
    assert res1["individuals_evaluated"] == 4
    assert (run_dir / "checkpoints/gen_0000.json").exists()
    assert (run_dir / "checkpoints/gen_0000_best.npz").exists()

    # Resume for a second generation.
    cfg2 = dict(cfg, generations=2)
    res2 = run_evolution(run_dir, cfg2, resume=True)
    assert res2["individuals_evaluated"] == 8
    assert (run_dir / "checkpoints/gen_0001.json").exists()
    with contextlib.closing(connect(run_dir)) as db:
        gens = db.execute("SELECT gen FROM generations ORDER BY gen").fetchall()
        assert [r[0] for r in gens] == [0, 1]
        inds = db.execute("SELECT COUNT(*) FROM individuals").fetchone()[0]
        assert inds == 8
    ck = json.loads((run_dir / "checkpoints/gen_0001.json").read_text())
    assert ck["best_genome"] == sanitize_genome(ck["best_genome"])
    assert "best_state" in ck
