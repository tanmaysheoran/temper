"""Crash-safe SQLite WAL archive, batched compressed episodes, neural trace sampling, & resource watchdog."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ..store import ROOT, atomic_json, dump, npz, plain, system_info

V2_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS generations(
    seed_run INTEGER NOT NULL,
    gen INTEGER NOT NULL,
    population INTEGER,
    curriculum_level INTEGER,
    best REAL,
    median REAL,
    mean REAL,
    worst REAL,
    variance REAL,
    diversity REAL,
    pareto_size INTEGER,
    species_count INTEGER,
    val_fitness REAL,
    val_l1_success REAL,
    val_oneshot REAL,
    val_delayed REAL,
    val_retention REAL,
    val_autonomy_spikes REAL,
    mean_units REAL,
    mean_ops REAL,
    seconds REAL,
    ram_mib REAL,
    disk_mib REAL,
    best_id TEXT,
    worst_id TEXT,
    champion_json TEXT,
    checkpoint_path TEXT,
    PRIMARY KEY(seed_run, gen)
);
CREATE TABLE IF NOT EXISTS individuals(
    id TEXT PRIMARY KEY,
    seed_run INTEGER NOT NULL,
    gen INTEGER NOT NULL,
    parents TEXT,
    genome TEXT,
    mutation TEXT,
    species INTEGER,
    curriculum_level INTEGER,
    fitness REAL,
    components TEXT,
    objectives TEXT,
    selected TEXT,
    n_episodes INTEGER,
    seconds REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_ind_seed_gen ON individuals(seed_run, gen);
CREATE TABLE IF NOT EXISTS episodes(
    id TEXT PRIMARY KEY,
    phase TEXT,
    seed_run INTEGER,
    gen INTEGER,
    individual TEXT,
    level TEXT,
    model TEXT,
    seed INTEGER,
    metrics TEXT,
    artifact TEXT,
    seconds REAL
);
CREATE INDEX IF NOT EXISTS idx_ep_phase_model ON episodes(phase, model, level);
CREATE TABLE IF NOT EXISTS interventions(
    intervention TEXT PRIMARY KEY,
    seeds INTEGER,
    metrics TEXT
);
CREATE TABLE IF NOT EXISTS baselines(
    model TEXT NOT NULL,
    regime TEXT NOT NULL,
    level TEXT NOT NULL,
    seeds INTEGER,
    metrics TEXT,
    PRIMARY KEY(model, regime, level)
);
CREATE TABLE IF NOT EXISTS inheritance(
    condition TEXT PRIMARY KEY,
    seeds INTEGER,
    metrics TEXT
);
CREATE TABLE IF NOT EXISTS progress_reports(
    idx INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL,
    elapsed_seconds REAL,
    summary_json TEXT,
    report_path TEXT
);
"""


def connect_v2(run_dir: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(Path(run_dir) / "study.sqlite", timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    return db


def initialize_v2_run(run_dir: Path, config: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("checkpoints", "episodes", "neural_traces", "progress", "report"):
        (run_dir / sub).mkdir(exist_ok=True)
    with contextlib.closing(connect_v2(run_dir)) as db:
        db.executescript(V2_SCHEMA)
        meta_items = {
            "version": "v2",
            "run_id": run_dir.name,
            "created": time.time(),
            "config": config,
            "system": system_info(),
            "storage_policy": {
                "generation_records": "comprehensive (every seed_run, every gen in SQLite + JSON checkpoint)",
                "individual_records": "comprehensive (every individual genome, lineage, fitness components in SQLite)",
                "episode_trajectories": "comprehensive compressed per-generation NPZ batches (episodes/seed_X/gen_YYYY.npz)",
                "full_neural_traces": "sampled & milestone comprehensive (gen 0, every champion breakthrough, every trace_every_gens, representative failures, all 22 causal interventions, final held-out exemplars)",
            },
        }
        db.executemany("INSERT OR REPLACE INTO meta VALUES(?,?)", [(k, dump(v)) for k, v in meta_items.items()])
        db.commit()
    atomic_json(run_dir / "config.json", config)
    manifest = run_dir / "manifest.jsonl"
    with manifest.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "initialized", "ts": time.time(), "run_id": run_dir.name}) + "\n")


def append_manifest(run_dir: Path, event: dict[str, Any]) -> None:
    manifest = run_dir / "manifest.jsonl"
    with manifest.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), **event}, default=plain) + "\n")


def save_generation_episodes(run_dir: Path, seed_run: int, gen: int, trajectories: dict[str, np.ndarray]) -> str:
    """Persist all compressed episode trajectories for one generation in a single NPZ file."""
    folder = run_dir / "episodes" / f"seed_{seed_run}"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"gen_{gen:05d}.npz"
    if trajectories:
        npz(dest, trajectories)
    return str(dest.relative_to(run_dir))


def save_neural_trace(run_dir: Path, tag: str, trace_frames: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> str:
    """Persist full-resolution tick-by-tick neural recordings (spikes, membrane, STP, memory, motor, neuromod)."""
    if not trace_frames:
        return ""
    folder = run_dir / "neural_traces"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{tag}.npz"
    packed: dict[str, np.ndarray] = {}
    # Fixed-shape per-tick arrays stack directly; variable-length edge arrays stored for tick 0 & final tick
    keys = list(trace_frames[0].keys())
    for k in keys:
        arrs = [np.asarray(fr[k]) for fr in trace_frames]
        shapes = {a.shape for a in arrs}
        if len(shapes) == 1:
            packed[k] = np.stack(arrs)
        else:
            packed[f"{k}_start"] = arrs[0]
            packed[f"{k}_end"] = arrs[-1]
    if extra:
        for k, v in extra.items():
            packed[k] = np.asarray(v)
    npz(dest, packed)
    return str(dest.relative_to(run_dir))


def resource_usage(run_dir: Path) -> dict[str, float]:
    """Measure process RSS RAM (MiB), host RAM availability (%), run directory size (MiB), & free disk (GiB)."""
    ram_mib = 0.0
    ram_used_pct = 0.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                ram_mib = float(line.split()[1]) / 1024.0
                break
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                mem[parts[0].rstrip(":")] = float(parts[1])
        if "MemTotal" in mem and "MemAvailable" in mem:
            ram_used_pct = 100.0 * (1.0 - mem["MemAvailable"] / max(1.0, mem["MemTotal"]))
    except OSError:
        pass

    dir_bytes = 0
    for root, _, files in os.walk(run_dir):
        for fn in files:
            try:
                dir_bytes += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    disk_free_gib = shutil.disk_usage(run_dir).free / (1024 ** 3)
    return {
        "ram_mib": ram_mib,
        "ram_used_pct": ram_used_pct,
        "run_disk_mib": dir_bytes / (1024 ** 2),
        "run_disk_gib": dir_bytes / (1024 ** 3),
        "disk_free_gib": disk_free_gib,
    }
