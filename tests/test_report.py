"""End-to-end mini study and report generation verification (MD, HTML, PDF, CSV, JSON)."""
import json

from ng.report import generate
from ng.run import main as run_main


def test_mini_study_and_report_artifacts(tmp_path):
    cfg = {
        "version": 2, "seed": 21, "population": 4, "generations": 1, "min_generations": 5,
        "individual_budget": 4, "mutation": 0.2, "workers": 1,
        "train_reps": 1, "validation_reps": 1, "test_groups": 2, "episodes_per_group": 1,
        "probe_seeds": 2, "reach_budget": 24, "window": 12,
        "maintenance_threshold": 0.9, "recall_threshold": 0.9,
        "retention_threshold": 0.9, "success_threshold": 0.9,
        "record_every": 0, "chunk": 16, "record_exemplar": True,
        "fitness_weights": {
            "reach_speed": 0.14, "active_efficiency": 0.07, "few_shot": 0.13,
            "maintenance": 0.22, "comfort": 0.12, "economy": 0.04, "retention": 0.09,
            "adaptation": 0.08, "spike_cost": 0.025, "operation_cost": 0.035, "size": 0.05,
        },
    }
    cfg_path = tmp_path / "mini.json"
    cfg_path.write_text(json.dumps(cfg))
    out_runs = tmp_path / "runs"
    run_dir = run_main(["--config", str(cfg_path), "--output", str(out_runs), "--skip-report", "--skip-robustness"])
    rep_dir = tmp_path / "reports"
    summary = generate(run_dir, rep_dir)

    for fname in (
        "final_report.md", "final_report.html", "final_report.pdf",
        "experiment_summary.csv", "generation_summary.csv", "best_architecture.json",
    ):
        p = rep_dir / fname
        assert p.exists() and p.stat().st_size > 100, fname

    md = (rep_dir / "final_report.md").read_text()
    for heading in (
        "## 1. Executive summary",
        "## 7. Baseline comparisons",
        "## 16. Ablation studies",
        "## 20. Conclusions",
        "## 21. Recommendations",
    ):
        assert heading in md
    assert summary["run_id"] == run_dir.name
