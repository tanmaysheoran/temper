"""Reconstruct a historical elite and observe one uninterrupted lifetime."""

import json
import random
import time
from contextlib import closing
from itertools import groupby

from temper import validate_genome
from .brain import Brain, founder
from .endurance import endurance_order
from .evolution import breed, connect, load, make_profile
from .room import Case, Room, cases, seed_for
from .run import read
from .trials import lifetime, metrics, ranked, totals


def recover(path, config, genome, elite_id):
    with closing(connect(path, readonly=True)) as db:
        hit = db.execute("SELECT generation, summary FROM generations WHERE "
                         "json_extract(summary, '$.elite') = ?", (elite_id,)).fetchone()
        if hit is None:
            raise ValueError(f"no recorded generation elite named {elite_id}")
        target, summary = hit
        summary = json.loads(summary)
        rng = random.Random(seed_for(config["seed"], "founders"))
        population = [make_profile(0, i, founder(genome, rng)) for i in range(config["population"])]
        rows = db.execute("SELECT generation,id,data FROM lineages WHERE generation <= ? "
                          "ORDER BY generation,id", (target,))
        for generation, group in groupby(rows, key=lambda row: row[0]):
            for profile, (_, name, raw) in zip(population, group, strict=True):
                record = json.loads(raw)
                if (name != profile["id"] or record["parent"] != profile["parent"]
                        or record["donor"] != profile["donor"] or record["rule"] != profile["genes"]["rule"]):
                    raise ValueError(f"lineage mismatch at {name}")
                profile["score"] = record["score"]
            if "ticks_alive" in population[0]["score"]:
                order = endurance_order(population)
                elite = order[0]
            else:
                order = ranked(population)
                elite = max(order, key=lambda p: (p["score"]["survival"], p["score"]["comfort"]))
            if generation == target:
                break
            population = breed(genome, config, generation, order, elite)
        else:
            raise ValueError("missing elite lineage")
    if summary["stage"] == 4:
        trial = lifetime(genome, config, Case(4, "remap", summary["seed"]), elite)
        score = dict(metrics(totals([trial])), ticks_alive=trial["ticks_alive"])
    else:
        suite = cases(config["seed"], "selection", target, [summary["stage"]], config["selection_repeats"])
        score = metrics(totals(lifetime(genome, config, case, elite) for case in suite))
    if elite["id"] != elite_id or score != summary["score"]:
        raise ValueError("recovered circuit failed the original selection replay")
    return elite


def observe(path, elite_id, *, from_record=False):
    config = read(path / "config.json")
    genome = validate_genome(read(path / "genome.json"))
    with closing(connect(path, readonly=True)) as db:
        state = load(db)
    record = state.get("endurance_best") or {}
    skip = 0
    if record.get("id") == elite_id:
        elite = state.get("endurance_champion")
        if not elite or elite["id"] != elite_id:
            raise ValueError("endurance record is missing its matching controller blueprint")
        seed = record["seed"]
        stage = 4
        print(f"Loaded {elite_id} from the endurance checkpoint. "
              f"Recorded alive at tick {record['ticks_alive']:,}.", flush=True)
        if from_record:
            skip = record["ticks_alive"]
            print(f"Rebuilding the lifetime through tick {skip:,} at simulation speed…", flush=True)
    else:
        if from_record:
            raise ValueError("--from-record requires the saved endurance record holder")
        print(f"Recovering and verifying {elite_id}…", flush=True)
        elite = recover(path, config, genome, elite_id)
        seed = seed_for(config["seed"], "observation", 0, 3, "remap", 0)
        stage = 3
    room = Room(config["room"], Case(stage, "remap", seed), None)
    brain = Brain(genome, elite["genes"], config["brain"], seed, "intact")
    print(f"Stage {stage} room seed {seed}. Ctrl+C ends observation.", flush=True)
    watch(room, brain, elite["donor"], skip=skip)


def watch(room, brain, donor, *, skip=0):
    low, high = room.cfg["comfort"]
    comfortable = 0
    excursion = 0.0
    try:
        while not room.done:
            if room.tick == room.remap_tick:
                brain.receive(donor)
            button = brain.act(room.observe(), room.impairment, len(room.mapping), room.tick)
            before = room.devices.copy()
            room.step(button)
            comfortable += low <= room.temp <= high
            excursion += max(low - room.temp, room.temp - high, 0)
            if room.tick <= skip:
                if room.death:
                    raise ValueError(f"replay died at tick {room.tick} before reproducing the saved record")
                if room.tick == skip:
                    print(f"Reached saved tick {skip:,} alive. Continuing observation.", flush=True)
                elif room.tick % 50000 == 0:
                    print(f"Replayed {room.tick:,} / {skip:,} ticks", flush=True)
                continue
            changes = ", ".join(f"{key}={'on' if value else 'off'}" for key, value in room.devices.items()
                                if value != before[key])
            print(f"{room.tick:5}  {room.temp:5.2f} °C  health {room.health:.1%}  "
                  f"button {button if button is not None else '—'}  changes {changes or '—'}  "
                  f"comfort {comfortable/room.tick:.1%}"
                  + ("  panel remapped" if room.tick == room.remap_tick else ""), flush=True)
            if not room.done:
                time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    print(f"Ended: {room.death or 'stopped manually, alive'} | {room.tick} ticks | "
          f"comfort {comfortable/max(1, room.tick):.1%} | "
          f"mean excursion {excursion/max(1, room.tick):.2f} °C | energy {room.energy:.2f}")
