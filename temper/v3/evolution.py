"""Selection, validation and locked evaluation. Each generation is a SQLite transaction."""

import json
import hashlib
import multiprocessing as mp
import os
import random
import sqlite3
import time
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from temper import validate_genome
from .brain import founder, mutate
from .room import cases, seed_for
from .trials import BASELINES, INTERVENTIONS, layers, lifetime, metrics, ranked, spread, totals


def pack(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def validate_config(config):
    for key in ("workers", "population", "archive_size", "ticks", "validation_every",
                "selection_repeats", "validation_repeats"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["population"] < 4 or config["ticks"] < 12:
        raise ValueError("population must be at least 4 and ticks at least 12")
    if not 0 < config["final_minutes"] < 60 * config["hours"]:
        raise ValueError("final_minutes must fit inside hours")
    room = config["room"]
    l0, l1 = room["lethal"]
    s0, s1 = room["safe"]
    c0, c1 = room["comfort"]
    if not l0 < s0 < c0 < c1 < s1 < l1:
        raise ValueError("expected nested lethal, safe and comfort bounds")
    if not (0 <= room["max_impairment"] <= 1 and 0 <= room["inertia"] < 1):
        raise ValueError("invalid impairment or inertia")
    if any(room[k] <= 0 for k in ("injury_per_degree", "recovery", "leak", "cooling", "heating")):
        raise ValueError("room rates must be positive")
    brain = config["brain"]
    if (type(brain["substeps"]) is not int or brain["substeps"] < 1
            or brain["max_associations"] < 10 or brain["trace_drive"] < 0):
        raise ValueError("invalid brain settings")
    for cost in (*brain["cost"].values(), *room["device_energy"].values()):
        if cost < 0:
            raise ValueError("resource costs must be nonnegative")
    for key in ("promote_survival", "promote_comfort"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be a fraction")
    pack(config)


def preflight(config):
    checks = []
    for case in cases(config["seed"], "preflight", 0, (1, 2, 3), 1):
        result = lifetime(None, config, case, None, "reference")
        if not result["survived"] or result["comfort"] < 0.15:
            raise ValueError(f"reference controller failed feasibility check for {case}")
        checks.append(result)
    return checks


def connect(path, readonly=False):
    db_path = (path / "run.sqlite3").resolve()
    if readonly:
        return sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=15)
    return sqlite3.connect(db_path, timeout=15)


def save(db, state):
    db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?)", (pack(state),))


def load(db):
    return json.loads(db.execute("SELECT data FROM checkpoint WHERE id=1").fetchone()[0])


def make_profile(generation, index, genes, parent=None, donor=None):
    return {"id": f"g{generation:06d}-{index:03d}", "parent": parent, "genes": genes, "donor": donor}


def initialize(path, config, raw_genome):
    validate_config(config)
    genome = validate_genome(raw_genome)
    check = preflight(config)
    rng = random.Random(seed_for(config["seed"], "founders"))
    population = [make_profile(0, i, founder(genome, rng)) for i in range(config["population"])]
    path.mkdir(parents=True, exist_ok=False)
    atomic_json(path / "config.json", config)
    atomic_json(path / "genome.json", raw_genome)
    atomic_json(path / "preflight.json", check)
    package = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(package.rglob("*.py"))}
    atomic_json(path / "manifest.json", {"python": sys.version, "source_sha256": sources})
    now = time.time()
    state = {"generation": 0, "stage": 1, "promotions": [], "mastered": [], "population": population,
             "archive": [], "phase": "training", "started": now,
             "deadline": now + 3600 * config["hours"], "final_batches": 0, "groups": {},
             "last_training_seconds": 0, "last_final_seconds": 0}
    db = connect(path)
    try:
        db.executescript("""
            CREATE TABLE checkpoint(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
            CREATE TABLE generations(generation INTEGER PRIMARY KEY, summary TEXT NOT NULL);
            CREATE TABLE lineages(id TEXT PRIMARY KEY, generation INTEGER, data TEXT NOT NULL);
        """)
        with db:
            save(db, state)
    finally:
        db.close()


def init_worker(config, raw_genome):
    global worker_config, worker_genome
    worker_config, worker_genome = config, validate_genome(raw_genome)


def evaluate(task):
    profile, suite, condition = task
    return [lifetime(worker_genome, worker_config, case, profile, condition) for case in suite]


class BudgetExpired(Exception):
    pass


class Evaluator:
    def __init__(self, config, raw_genome, deadline):
        self.deadline = deadline
        self.pool = mp.get_context("fork").Pool(config["workers"], init_worker, (config, raw_genome))

    def __call__(self, tasks):
        job = self.pool.map_async(evaluate, tasks, chunksize=1)
        try:
            return job.get(None if self.deadline is None else max(0, self.deadline - time.time()))
        except mp.TimeoutError as error:
            raise BudgetExpired from error

    def close(self):
        self.pool.terminate()
        self.pool.join()


def profile_only(candidate):
    return {k: candidate[k] for k in ("id", "parent", "genes", "donor")}


def breed(genome, config, gen, order, elite):
    seed = config["seed"]
    branch = config.get("branch")
    if branch and gen >= branch["fork_generation"]:
        seed = seed_for(seed, "branch", branch["name"])
    rng = random.Random(seed_for(seed, "breed", gen))
    parents = order[:max(2, len(order)//3)]
    offspring = []
    for i in range(len(order)):
        parent = parents[i] if i < min(2, len(parents)) else rng.choice(parents)
        teacher = next(p for p in (elite, *order) if p["id"] != parent["id"])
        donor = {"id": teacher["id"], "rule": teacher["genes"]["rule"]}
        genes = parent["genes"] if i < 2 else mutate(genome, parent["genes"], rng, config["brain"]["max_associations"])
        offspring.append(make_profile(gen+1, i, genes, parent["id"], donor))
    return offspring


def save_branch_history(db, generation, evaluations):
    import zlib
    db.execute("CREATE TABLE IF NOT EXISTS evaluation_history "
               "(generation INTEGER PRIMARY KEY, json_zlib BLOB NOT NULL)")
    db.execute("INSERT INTO evaluation_history VALUES (?, ?)",
               (generation, zlib.compress(pack(evaluations).encode(), level=1)))


def training_step(db, state, config, genome, batch):
    begin = time.monotonic()
    gen, stage = state["generation"], state["stage"]
    pop = state["population"]
    suite = cases(config["seed"], "selection", gen, [stage], config["selection_repeats"])
    rows = batch([(p, suite, "intact") for p in pop])
    scored = [dict(p, score=metrics(totals(result))) for p, result in zip(pop, rows, strict=True)]
    order = ranked(scored)
    elite = max(order, key=lambda p: (p["score"]["survival"], p["score"]["comfort"]))
    archive = state["archive"]
    if gen % config["validation_every"] == 0:
        valid_suite = cases(config["seed"], "validation", 0, (1, 2, 3), config["validation_repeats"])
        nominees = list({p["id"]: p for p in (elite, *order[:3])}.values())
        # Founders train before the first teacher exists. Once selected, give a
        # founder finalist the same training-only source of know-how as its peers.
        for i, p in enumerate(nominees):
            if p["donor"] is None:
                teacher = next(q for q in (elite, *order) if q["id"] != p["id"])
                nominees[i] = dict(p, donor={"id": teacher["id"], "rule": teacher["genes"]["rule"]})
        valid_rows = batch([(p, valid_suite, "intact") for p in nominees])
        candidates = archive + [dict(profile_only(p), score=metrics(totals(result)))
                                for p, result in zip(nominees, valid_rows, strict=True)]
        archive = spread(next(layers(candidates)))[:config["archive_size"]]
    offspring = breed(genome, config, gen, order, elite)
    meets_target = (elite["score"]["survival"] >= config["promote_survival"]
                    and elite["score"]["comfort"] >= config["promote_comfort"])
    if meets_target and stage not in state["mastered"]:
        state["mastered"].append(stage)
    promote = stage < 3 and meets_target
    summary = {"stage": stage, "elite": elite["id"], "score": elite["score"],
               "population": len(pop), "pareto_size": len(next(layers(scored))),
               "transfer_events": sum(p["score"]["transfers"] for p in scored),
               "seconds": time.monotonic()-begin}
    if promote:
        state["promotions"].append({"after_generation": gen, "stage": stage+1})
    state.update(generation=gen+1, stage=stage+int(promote), population=offspring, archive=archive,
                 last_training_seconds=summary["seconds"])
    with db:
        db.execute("INSERT INTO generations VALUES(?,?)", (gen, pack(summary)))
        for p, result in zip(scored, rows, strict=True):
            entry = {"parent": p["parent"], "rule": p["genes"]["rule"], "donor": p["donor"], "score": p["score"],
                     "post_exchange": [dict(seed=r["seed"], edits=r["post_exchange_edits"]) for r in result if r["transfer"]]}
            db.execute("INSERT INTO lineages VALUES(?,?,?)", (p["id"], gen, pack(entry)))
        if config.get("branch"):
            history = {"population": pop, "selection": rows}
            if gen % config["validation_every"] == 0:
                history["validation"] = [{"id": p["id"], "trials": result}
                                         for p, result in zip(nominees, valid_rows, strict=True)]
            save_branch_history(db, gen, history)
        save(db, state)


def final_step(db, state, config, batch):
    begin = time.monotonic()
    suite = cases(config["seed"], "locked", state["final_batches"], (1, 2, 3), 1)
    tasks = [(p, suite, condition) for p in state["archive"] for condition in INTERVENTIONS]
    tasks.extend((None, suite, condition) for condition in BASELINES)
    results = batch(tasks)
    for (p, _, condition), rows in zip(tasks, results, strict=True):
        key = f"{p['id'] if p else 'baseline'}/{condition}"
        groups = state["groups"].setdefault(key, {})
        for row in rows:
            for group in ("all", f"{row['stage']}/{row['mode']}"):
                counter = Counter(groups.get(group, {}))
                counter.update(totals([row]))
                groups[group] = dict(counter)
    state["final_batches"] += 1
    state["last_final_seconds"] = time.monotonic()-begin
    with db:
        save(db, state)


def brief(state):
    return {key: state[key] for key in ("generation", "phase", "stage", "started", "deadline",
                                        "final_batches", "last_training_seconds", "last_final_seconds")} | {
        "stage_count": 4 if state.get("stage_four") else 3,
        "endurance_best": state.get("endurance_best"),
        "validation_front": [p["id"] for p in state["archive"]], "mastered": state["mastered"],
        "started_at": datetime.fromtimestamp(state["started"]).astimezone().isoformat(timespec="seconds"),
        "deadline_at": (datetime.fromtimestamp(state["deadline"]).astimezone().isoformat(timespec="seconds")
                        if state["deadline"] is not None else None)}
