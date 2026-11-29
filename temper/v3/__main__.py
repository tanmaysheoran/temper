"""Command-line entry points for the two Temper v3 harnesses."""

import argparse
import json
import random
import sys
from pathlib import Path

from temper import validate_genome
from .brain import founder
from .evolution import connect, initialize, load, validate_config
from .room import Case, MODES
from .run import example_case, execute, read
from .trials import BASELINES, INTERVENTIONS, lifetime

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Temper v3 AC-room and evolution harnesses")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("start", "smoke", "resume", "status", "stop", "replay", "room"):
        p = sub.add_parser(name)
        if name != "room":
            p.add_argument("run", type=Path)
        if name in ("start", "smoke", "room"):
            p.add_argument("--config", type=Path, default=ROOT / "configs/v3.json")
            p.add_argument("--genome", type=Path, default=ROOT / "genomes/default.json")
        if name in ("room", "replay"):
            p.add_argument("--trace", action="store_true", help="include a per-tick JSON trace")
            p.add_argument("--condition", choices=(*INTERVENTIONS, *BASELINES), default="intact")
        if name == "room":
            p.add_argument("--brain", type=Path, help="saved finalist profile (default: seeded founder)")
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--stage", type=int, choices=(1, 2, 3), default=1)
            p.add_argument("--mode", choices=MODES, default="fixed")
        if name == "replay":
            p.add_argument("brain", help="saved finalist ID")
    a = parser.parse_args(argv)
    if a.cmd in ("start", "smoke", "room"):
        cfg, raw = read(a.config), read(a.genome)
        validate_config(cfg)
    if a.cmd == "room":
        genome = validate_genome(raw)
        profile = read(a.brain) if a.brain else {"genes": founder(genome, random.Random(cfg["seed"]))}
        result = lifetime(genome, cfg, Case(a.stage, a.mode, a.seed), profile, a.condition, a.trace)
    elif a.cmd in ("start", "smoke"):
        if a.cmd == "smoke":
            cfg.update(population=4, workers=2, validation_every=1, selection_repeats=1,
                       ticks=48, archive_size=2, hours=0.1, final_minutes=2)
        initialize(a.run, cfg, raw)
        if a.cmd == "smoke":
            execute(a.run, pause_after=1, smoke=True)
            state = execute(a.run, resume=True, smoke=True)
            db = connect(a.run, readonly=True)
            try:
                transfers = sum(json.loads(s)["transfer_events"] for s, in db.execute("SELECT summary FROM generations"))
            finally:
                db.close()
            if not (transfers and state["generation"] == 2 and state["final_batches"] == 1):
                raise ValueError("smoke run failed its exchange, restart or held-out evaluation checks")
        else:
            execute(a.run)
        result = read(a.run / "status.json")
    elif a.cmd == "resume":
        execute(a.run, resume=True)
        result = read(a.run / "status.json")
    elif a.cmd == "status":
        result = read(a.run / "status.json")
        db = connect(a.run, readonly=True)
        try:
            recent = db.execute("SELECT summary FROM generations ORDER BY generation DESC LIMIT 1").fetchone()
            result["last_generation"] = json.loads(recent[0]) if recent else None
        finally:
            db.close()
    elif a.cmd == "stop":
        db = connect(a.run, readonly=True)
        try:
            phase = load(db)["phase"]
        finally:
            db.close()
        if phase != "complete":
            (a.run / "STOP").touch()
        result = {"phase": phase, "stop_requested": phase != "complete"}
    else:
        cfg, genome = read(a.run / "config.json"), validate_genome(read(a.run / "genome.json"))
        profile = read(a.run / "finalists" / (a.brain + ".json"))
        result = lifetime(genome, cfg, example_case(cfg), profile, a.condition, a.trace)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
