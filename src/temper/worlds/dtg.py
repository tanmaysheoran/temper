"""POET PATA-EC + XLand Dynamic Task Generation (DTG) Goldilocks Autocurriculum (#26, #28)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TaskDescriptor:
    task_id: int
    domain: str  # "thermal_probe" | "thermal_endurance" | "foraging" | "cognitive_dms"
    swap_min_probe: int = 8
    swap_max_probe: int = 16
    delay_max: int = 0
    noise_std: float = 0.0
    steps_per_season: int = 120
    n_trials: int = 24
    swap: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pata_ec_vector(agent_scores: np.ndarray) -> np.ndarray:
    """Compute PATA-EC rank-normalized behavioral characterization vector (#26)."""
    arr = np.asarray(agent_scores, dtype=np.float64)
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[np.argsort(arr)] = np.arange(arr.size, dtype=np.float64)
    if arr.size > 1:
        ranks = ranks / (arr.size - 1) - 0.5
    return ranks


class DynamicTaskGenerator:
    """Generates procedural environments filtered to the Goldilocks band and ranked by PATA-EC."""

    def __init__(
        self,
        min_score: float = 0.20,
        max_score: float = 0.85,
        seed: int = 0,
    ) -> None:
        self.min_score = float(min_score)
        self.max_score = float(max_score)
        self.rng = np.random.default_rng(seed)
        self.archive_vectors: list[np.ndarray] = []
        self.accepted_tasks: list[TaskDescriptor] = []
        self.rejected_count = 0
        self.next_id = 0

    def propose_candidates(
        self,
        n: int = 8,
        *,
        domains: tuple[str, ...] = ("thermal_probe", "foraging", "thermal_endurance"),
        noise_levels: tuple[float, ...] = (0.0, 0.05, 0.15, 0.25),
    ) -> list[TaskDescriptor]:
        cands = []
        for _ in range(n):
            domain = str(self.rng.choice(domains))
            if domain == "thermal_probe":
                swap = bool(self.rng.integers(0, 2))
                noise_std = float(self.rng.choice(noise_levels)) if len(noise_levels) > 0 else 0.0
                cands.append(
                    TaskDescriptor(
                        task_id=self.next_id,
                        domain=domain,
                        swap=swap,
                        swap_min_probe=int(self.rng.integers(5, 9)),
                        swap_max_probe=int(self.rng.integers(10, 16)),
                        delay_max=int(self.rng.integers(0, 3)),
                        noise_std=noise_std,
                        n_trials=20,
                    )
                )
            elif domain == "cognitive_dms":
                cands.append(
                    TaskDescriptor(
                        task_id=self.next_id,
                        domain=domain,
                        noise_std=0.0,
                        n_trials=int(self.rng.choice((32, 48, 64))),
                    )
                )
            elif domain == "foraging":
                cands.append(
                    TaskDescriptor(
                        task_id=self.next_id,
                        domain=domain,
                        noise_std=0.0,
                        steps_per_season=int(self.rng.choice((80, 100, 120))),
                    )
                )
            else:
                cands.append(
                    TaskDescriptor(
                        task_id=self.next_id,
                        domain=domain,
                        swap_min_probe=int(self.rng.integers(5, 10)),
                        swap_max_probe=int(self.rng.integers(10, 18)),
                        delay_max=int(self.rng.integers(0, 3)),
                        noise_std=float(self.rng.choice(noise_levels)) if len(noise_levels) > 0 else 0.0,
                        steps_per_season=int(self.rng.choice((80, 120, 160))),
                    )
                )
            self.next_id += 1
        return cands

    def score_and_select(
        self,
        candidates: list[TaskDescriptor],
        scores_matrix: np.ndarray,  # shape (len(candidates), n_agents)
        top_k: int = 4,
        max_per_domain: int | None = None,
    ) -> list[TaskDescriptor]:
        """Filter tasks to Goldilocks [min_score, max_score] and pick learnable + novel via PATA-EC."""
        scored: list[tuple[float, TaskDescriptor, np.ndarray]] = []
        for idx, desc in enumerate(candidates):
            agent_scores = np.asarray(scores_matrix[idx], dtype=np.float64)
            mean_s = float(np.mean(agent_scores))
            if not (self.min_score <= mean_s <= self.max_score):
                self.rejected_count += 1
                continue
            pata = pata_ec_vector(agent_scores)
            if not self.archive_vectors:
                novelty = 1.0
            else:
                dists = [float(np.linalg.norm(pata - v)) for v in self.archive_vectors[-32:]]
                novelty = float(np.mean(sorted(dists)[:3]))
            learnability = float(np.std(agent_scores))
            priority = (learnability + 0.05) * (0.35 + novelty)
            scored.append((priority, desc, pata))

        scored.sort(key=lambda item: -item[0])
        selected: list[TaskDescriptor] = []
        counts: dict[str, int] = {}
        for _, desc, pata in scored:
            if max_per_domain is not None and counts.get(desc.domain, 0) >= max_per_domain:
                continue
            selected.append(desc)
            counts[desc.domain] = counts.get(desc.domain, 0) + 1
            self.accepted_tasks.append(desc)
            self.archive_vectors.append(pata)
            if len(selected) >= top_k:
                break
        return selected
