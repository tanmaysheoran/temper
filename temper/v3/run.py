"""Durable local runs, selected replays and the final tradeoff report."""

import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from temper import validate_genome
from .evolution import (BudgetExpired, Evaluator, atomic_json, brief, connect, final_step,
                        load, save, training_step)
from .room import cases
from .trials import BASELINES, INTERVENTIONS, layers, lifetime, metrics


def read(path):
    return json.loads(path.read_text())


def example_case(config):
    return cases(config["seed"], "locked", 0, (3,), 1)[-1]


def write_examples(path, state, config, genome):
    directory = path / "finalists"
    directory.mkdir(exist_ok=True)
    case = example_case(config)
    for p in state["archive"]:
        atomic_json(directory / (p["id"] + ".json"), p)
        result = lifetime(genome, config, case, p, record=True)
        atomic_json(directory / (p["id"] + ".replay.json"), result)


def report(path, state):
    data = {key: {group: metrics(sums) for group, sums in groups.items()}
            for key, groups in state["groups"].items()}
    front = []
    if data:
        finalists = [dict(id=p["id"], score=data[p["id"] + "/intact"]["all"]) for p in state["archive"]]
        front = next(layers(finalists))
    winners = [p["id"] for p in front]
    atomic_json(path / "results.json", {"winners": winners, "metrics": data, "totals": state["groups"],
                                       "promotions": state["promotions"], "status": brief(state)})
    rows = ["# Temper v3 results", "",
            f"Completed generations: {state['generation']}. Completed locked batches: {state['final_batches']} "
            f"of nine matched rooms per controller and condition.", "",
            f"Training reached stage {state['stage']} of 3. Promotion records are in `results.json`.",
            "", "## Held-out results", "",
            "| Controller | Survival | Time in comfort | Mean excursion (°C) | Neural cost¹ | Device energy¹ |",
            "|---|---:|---:|---:|---:|---:|"]
    def number(value):
        return "—" if value is None else f"{value:.2f}"
    for p in state["archive"]:
        k = p["id"] + "/intact"
        if k in data:
            s = data[k]["all"]
            label = p["id"] + (" (Pareto)" if p["id"] in winners else "")
            rows.append(f"| {label} | {s['survival']:.1%} | {s['comfort']:.1%} | {s['excursion']:.2f} | "
                        f"{number(s['neural'])} | {number(s['energy'])} |")
    for b in BASELINES:
        key = "baseline/" + b
        if key in data:
            s = data[key]["all"]
            rows.append(f"| {b} | {s['survival']:.1%} | {s['comfort']:.1%} | {s['excursion']:.2f} | — | {number(s['energy'])} |")
    rows += ["", "¹ Costs average over surviving trials. Pareto ranking credits cost only for full-suite survivors.",
             "Neural cost and room energy are separate simulation units. The reference baseline knows the panel mapping.",
             "", "## Paired interventions", "",
             "Positive differences mean enabling the mechanism helped on these seeds. Zero means no measured change.",
             "", "| Brain | Enabled mechanism | Survival difference (pp) | Comfort difference (pp) |",
             "|---|---|---:|---:|"]
    for p in state["archive"]:
        key = p["id"]
        if key + "/intact" not in data:
            continue
        intact = data[key + "/intact"]["all"]
        for intervention in INTERVENTIONS[1:]:
            other = data[key + "/" + intervention]["all"]
            rows.append(f"| {key} | {intervention.removeprefix('no_')} | "
                        f"{100*(intact['survival']-other['survival']):+.2f} | "
                        f"{100*(intact['comfort']-other['comfort']):+.2f} |")
    rows += ["", "See `results.json` for individual stage/panel strata, injury causes, edit and resource counts.",
             "The locked set orders only the finalists selected by validation. Deltas are descriptive paired means.",
             "Stages below the training mastery criterion: " +
             (", ".join(str(s) for s in (1, 2, 3) if s not in state["mastered"]) or "none") + ".",
             "", "## Replay", ""]
    for p in state["archive"]:
        rows.append(f"- `python3 -m temper.v3 replay '{path}' {p['id']}`")
    if not data:
        rows.append("No complete held-out batch was available within the wall-clock budget.")
    tmp = path / "report.md.tmp"
    tmp.write_text("\n".join(rows) + "\n")
    os.replace(tmp, path / "report.md")


def execute(path, *, resume=False, pause_after=None, smoke=False, until_mastery=False, stage_four=False):
    config, raw = read(path / "config.json"), read(path / "genome.json")
    genome = validate_genome(raw)
    with (path / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("a writer is already running in this directory") from exc
        if resume:
            (path / "STOP").unlink(missing_ok=True)
        db = connect(path)
        evaluator = None
        try:
            state = load(db)
            def status(label):
                atomic_json(path / "status.json", {**brief(state), "status": label,
                                                  "pid": os.getpid(), "updated": time.time()})
            if stage_four:
                if state["phase"] != "training":
                    raise ValueError("stage four requires a training checkpoint")
                state.update(stage_four=True, deadline=None)
                with db:
                    save(db, state)
            if until_mastery and 3 not in state["mastered"] and state["deadline"] is not None:
                if state["phase"] in ("final", "complete"):
                    # Keep all results and the exact checkpoint from the timed run.
                    snapshot = path / "timed-evaluation"
                    if not snapshot.exists():
                        with TemporaryDirectory(dir=path) as temporary:
                            backup = Path(temporary) / "snapshot"
                            shutil.copytree(path, backup, ignore=shutil.ignore_patterns(
                                Path(temporary).name, "writer.lock", "STOP"))
                            backup.rename(snapshot)
                    state.update(groups={}, final_batches=0, last_final_seconds=0)
                state.update(phase="training", deadline=None)
                with db:
                    save(db, state)
            if state["phase"] == "complete":
                report(path, state)
                return state
            status("running")
            evaluator = Evaluator(config, raw, state["deadline"])
            while state["phase"] == "training":
                if (path / "STOP").exists() or (pause_after and state["generation"] >= pause_after):
                    status("paused")
                    return state
                if state["deadline"] is None:
                    if state.get("stage_four") and 3 in state["mastered"]:
                        from .endurance import endurance_step
                        if state["stage"] == 3:
                            state["stage"] = 4
                            state["promotions"].append({"after_generation": state["generation"]-1, "stage": 4})
                            with db:
                                save(db, state)
                        if not endurance_step(path, db, state, config, genome, status):
                            status("paused")
                            return state
                        status("running")
                        continue
                    if 3 in state["mastered"]:
                        status("paused")
                        return state
                    training_step(db, state, config, genome, evaluator)
                    status("running")
                    continue
                cutoff = state["deadline"] - 60 * config["final_minutes"]
                if ((smoke and state["generation"] >= 2)
                    or time.time() + 1.3 * state["last_training_seconds"] >= cutoff):
                    break
                evaluator.deadline = cutoff
                try:
                    training_step(db, state, config, genome, evaluator)
                except BudgetExpired:
                    evaluator.close()
                    evaluator = Evaluator(config, raw, state["deadline"])
                    break
                status("running")
            if state["phase"] == "training":
                state["phase"] = "final"
                with db:
                    save(db, state)
            evaluator.deadline = state["deadline"]
            status("evaluating")
            if state["archive"] and not state["final_batches"] and time.time() < state["deadline"]:
                write_examples(path, state, config, genome)
            while state["archive"] and time.time() + max(2, 1.2 * state["last_final_seconds"]) < state["deadline"]:
                if (path / "STOP").exists():
                    status("paused")
                    return state
                try:
                    final_step(db, state, config, evaluator)
                except BudgetExpired:
                    break
                status("evaluating")
                if smoke:
                    break
            state["phase"] = "complete"
            with db:
                save(db, state)
            report(path, state)
            status("complete")
            return state
        except KeyboardInterrupt:
            status("paused")
            return state
        except BaseException:
            if "state" in locals():
                status("failed")
            raise
        finally:
            if evaluator is not None:
                evaluator.close()
            db.close()
