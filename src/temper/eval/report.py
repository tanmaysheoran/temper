"""Report & figure generator reading immutable runs/v4/ artifacts into reports/v4/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from temper.evolution.runner import RunStore


def _plot_gate_scorecard(summaries: dict[int, dict[str, Any]], out_path: Path) -> None:
    if not summaries:
        return
    gates = sorted(summaries.keys())
    labels = []
    values = []
    colors = []
    for g in gates:
        s = summaries[g]
        if g == 0:
            labels.append("Gate 0: Oracle")
            values.append(s.get("thermal", {}).get("oracle", 0.0))
        elif g == 1:
            labels.append("Gate 1: Twin Pair")
            values.append(s.get("twin_intact_ci", {}).get("mean", 0.0))
            labels.append("Gate 1: 1000-Dist")
            values.append(s.get("palimpsest_1000_m5_mean", 0.0))
            colors.extend(["#2b8a3e" if s.get("passed") else "#c92a2a"] * 2)
            continue
        elif g == 2:
            labels.append("Gate 2: Swap Rewire")
            values.append(s.get("swap_rewiring_on_mean", s.get("bottleneck_intact_post_ci", {}).get("mean", 0.0)))
        elif g == 3:
            labels.append("Gate 3: X-Domain DMS")
            values.append(s.get("transfer_dms_acc", 0.0))
        elif g == 4:
            labels.append("Gate 4: DTG OOD")
            values.append(s.get("dtg_ood_mean", 0.0))
        colors.append("#2b8a3e" if s.get("passed") else "#c92a2a")

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score / Accuracy")
    ax.set_title("Temper v4 Proof-Gate Scorecard")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_palimpsest(gate1_summary: dict[str, Any], out_path: Path) -> None:
    suite = gate1_summary.get("palimpsest_suite")
    if not suite:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=130)
    for name, entry in suite.items():
        acc = entry.get("acc", {})
        xs = sorted(int(k) for k in acc.keys())
        ys = [acc[str(k)] for k in xs]
        ax.plot(xs, ys, marker="o", linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_ylim(0.4, 1.03)
    ax.set_xlabel("Distinct Distractors (D)")
    ax.set_ylabel("1-Shot Bit Recall Accuracy")
    ax.set_title("Palimpsest Recall: Benna-Fusi Cascade (m=5) vs Scalar Synapse (m=1)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_evolution_curves(generations: list[dict[str, Any]], out_path: Path) -> None:
    if not generations:
        return
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in generations:
        by_seed.setdefault(int(row["seed_idx"]), []).append(row)

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    for s_idx, rows in sorted(by_seed.items()):
        rows.sort(key=lambda r: r["generation"])
        xs = [r["generation"] for r in rows]
        ys = [r.get("best_fitness", r.get("max_fitness", 0.0)) for r in rows]
        ax.plot(xs, ys, label=f"Seed {s_idx}", linewidth=1.8)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best Fitness")
    ax.set_title("Temper v4 Evolutionary Trajectory")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_report(run_dir: str | Path, out_dir: str | Path | None = None) -> Path:
    """Generate Markdown report, summary JSON, and Matplotlib figures for a v4 run directory."""
    rdir = Path(run_dir)
    if out_dir is None:
        out_path = Path("reports/v4") / rdir.name
    else:
        out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_dir = out_path / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[int, dict[str, Any]] = {}
    for g in range(5):
        p = rdir / f"gate{g}_summary.json"
        if p.exists():
            summaries[g] = json.loads(p.read_text(encoding="utf-8"))

    generations = []
    if (rdir / "run.sqlite3").exists():
        store = RunStore(rdir)
        generations = store.load_generations()
        store.close()

    _plot_gate_scorecard(summaries, fig_dir / "gate_scorecard.png")
    if 1 in summaries:
        _plot_palimpsest(summaries[1], fig_dir / "palimpsest_snr.png")
    if generations:
        _plot_evolution_curves(generations, fig_dir / "evolution_curves.png")

    lines = [f"# Temper v4 Report — `{rdir.name}`", ""]
    for g in sorted(summaries.keys()):
        s = summaries[g]
        status = "PASSED" if s.get("passed") else "FAILED"
        lines.append(f"## Gate {g} — **{status}** (`{s.get('elapsed_s', 0.0):.2f}s`)")
        lines.append("")
        lines.append("```json")
        compact = {k: v for k, v in s.items() if k not in ("seeds", "palimpsest_suite")}
        lines.append(json.dumps(compact, indent=2))
        lines.append("```")
        lines.append("")

    if (fig_dir / "gate_scorecard.png").exists():
        lines.append("![Gate Scorecard](figures/gate_scorecard.png)")
    if (fig_dir / "palimpsest_snr.png").exists():
        lines.append("![Palimpsest Recall](figures/palimpsest_snr.png)")
    if (fig_dir / "evolution_curves.png").exists():
        lines.append("![Evolution Curves](figures/evolution_curves.png)")
    lines.append("")

    report_md = out_path / "report.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")
    (out_path / "summary.json").write_text(
        json.dumps({"run": rdir.name, "gates": summaries, "generations_count": len(generations)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_md
