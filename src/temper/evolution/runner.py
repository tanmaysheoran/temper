"""Transactional SQLite run checkpointing and manifest persistence under runs/v4/."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def collect_source_manifest(src_root: Path) -> dict[str, Any]:
    hashes = {
        str(p.relative_to(src_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(src_root.rglob("*.py"))
    }
    return {
        "python": sys.version,
        "source_sha256": hashes,
    }


class RunStore:
    """Atomic SQLite store for Temper v4 runs, generations, and proof-gate telemetry."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "run.sqlite3"
        self.db = sqlite3.connect(self.db_path, timeout=15)
        with self.db:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS generations(
                    seed_idx INTEGER NOT NULL,
                    generation INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    PRIMARY KEY (seed_idx, generation)
                );
                CREATE TABLE IF NOT EXISTS checkpoints(
                    seed_idx INTEGER PRIMARY KEY,
                    generation INTEGER NOT NULL,
                    theta_json TEXT NOT NULL,
                    fitness REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts(name TEXT PRIMARY KEY, payload TEXT NOT NULL);
                """
            )

    def save_manifest(self, config_dict: dict[str, Any]) -> None:
        atomic_json(self.run_dir / "config.json", config_dict)
        src_root = Path(__file__).resolve().parents[1]
        manifest = collect_source_manifest(src_root)
        atomic_json(self.run_dir / "manifest.json", manifest)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO metadata VALUES ('config', ?)",
                (json.dumps(config_dict),),
            )

    def log_generation(self, seed_idx: int, generation: int, summary: dict[str, Any], best_theta: list[float], best_fitness: float) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO generations VALUES (?, ?, ?)",
                (int(seed_idx), int(generation), json.dumps(summary)),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?, ?)",
                (int(seed_idx), int(generation), json.dumps(best_theta), float(best_fitness)),
            )

    def save_artifact(self, name: str, payload: dict[str, Any]) -> None:
        atomic_json(self.run_dir / f"{name}.json", payload)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts VALUES (?, ?)",
                (name, json.dumps(payload)),
            )

    def load_generations(self, seed_idx: int | None = None) -> list[dict[str, Any]]:
        if seed_idx is None:
            rows = self.db.execute(
                "SELECT seed_idx, generation, summary FROM generations ORDER BY seed_idx, generation"
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT seed_idx, generation, summary FROM generations WHERE seed_idx = ? ORDER BY generation",
                (int(seed_idx),),
            ).fetchall()
        out = []
        for s_idx, gen, raw in rows:
            item = json.loads(raw)
            item["seed_idx"] = s_idx
            item["generation"] = gen
            out.append(item)
        return out

    def close(self) -> None:
        self.db.close()
