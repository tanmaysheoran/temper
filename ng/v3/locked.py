"""Reproduce the original stage 6 champion evaluations from frozen V2 inputs."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ng.v2.runner import _eval_champion_chunk_worker

V2 = Path("runs/v2-overnight-e04ca71d440a")
OUT = Path("runs/v3-return-e04ca71d-01")


def main():
    champion = json.loads((V2 / "evolution_summary.json").read_text())["overall_champion"]
    archived = json.loads((V2 / "stage6_evaluation.json").read_text())["champion_locked_results"]
    jobs = []
    for level in (1, 2):
        indices = [r["idx"] for r in archived[str(level)] if level == 1 or r["demos"] == 1]
        for j in range(0, len(indices), 8):
            jobs.append(dict(level=level, split="test_locked", genome=champion["genome"], indices=indices[j:j+8]))
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for job, result in zip(jobs, pool.map(_eval_champion_chunk_worker, jobs)):
            level = job["level"]
            original = {r["idx"]: r for r in archived[str(level)]}
            for row in result["rows"]:
                rows.append(dict(level=level, matches_archive=row == original[row["idx"]], **row))
    (OUT / "locked.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
