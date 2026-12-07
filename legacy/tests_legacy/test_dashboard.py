"""Integration tests for dashboard live simulation, controls, and checkpoint loading."""
from ng.dashboard import Lab
from ng.evolution import run_evolution
from ng.store import initialize


def test_dashboard_step_reset_and_checkpoint_load(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    study = runs_dir / "study-test01"
    cfg = {
        "version": 2, "seed": 11, "population": 4, "generations": 1, "min_generations": 5,
        "individual_budget": 4, "mutation": 0.25, "workers": 1,
        "train_reps": 1, "validation_reps": 1, "test_groups": 2, "episodes_per_group": 1,
        "probe_seeds": 1, "reach_budget": 24, "window": 12,
        "maintenance_threshold": 0.9, "recall_threshold": 0.9,
        "retention_threshold": 0.9, "success_threshold": 0.9,
        "record_every": 0, "chunk": 16, "record_exemplar": False,
        "fitness_weights": {
            "reach_speed": 0.14, "active_efficiency": 0.07, "few_shot": 0.13,
            "maintenance": 0.22, "comfort": 0.12, "economy": 0.04, "retention": 0.09,
            "adaptation": 0.08, "spike_cost": 0.025, "operation_cost": 0.035, "size": 0.05,
        },
    }
    initialize(study, cfg)
    run_evolution(study, cfg, resume=False)

    lab = Lab(runs_dir, seed=7, start_worker=False)
    try:
        frame0 = lab.frame()
        assert frame0["step"] == 0
        frame1 = lab.control("step", {})
        assert frame1["step"] == 1
        assert len(frame1["history"]) == 2
        frame_r = lab.control("reset", {"seed": 19, "genome": {"recurrent": 32, "exploration": 0.05}})
        assert frame_r["step"] == 0
        assert frame_r["genome"]["recurrent"] == 32
        arch = lab.archive("study-test01")
        assert arch["checkpoints"] == ["gen_0000.json"]
        assert len(arch["generations"]) == 1
        loaded = lab.control("load", {"run": "study-test01", "checkpoint": "gen_0000.json"})
        assert loaded["checkpoint"] == "study-test01/gen_0000.json"
        stepped = lab.control("step", {})
        assert stepped["step"] == 1
    finally:
        lab.close()
