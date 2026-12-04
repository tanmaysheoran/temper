"""Precompute the caches the Temper v3 explorer serves.

Read-only on runs/. Every step writes one file under explorer/.cache and is
skipped when that file exists (use --force STEP to redo one, or --force all).

  python3 explorer/build.py            # everything (about 10 minutes on 8 cores)
  python3 explorer/build.py --only generations topology
"""

import argparse
import array
import json
import math
import multiprocessing as mp
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temper.v3.brain import ASSOC, DISINHIB, GATE, INHIB, INPUTS, OUTPUTS, founder  # noqa: E402
from temper.v3.endurance import endurance_order  # noqa: E402
from temper.v3.evolution import breed, make_profile  # noqa: E402
from temper.v3.room import DEVICES, SENSES, Case, Room, cases, seed_for  # noqa: E402
from temper.v3.trials import lifetime, lifetime_steps, ranked  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import CACHE, RUNS, TIMED, arm_setup, connect, device_mask, read, simulate  # noqa: E402

LOCKED_BATCHES = 576          # the plastic run's held-out evaluation size (9 rooms each)
PAIRED_BATCHES = 96           # paired intervention subset (864 rooms)
ENDURANCE_ROOMS = 200
ENDURANCE_CAP = 5000
LIFE_EXTEND = 500_000
DEATHS = {None: 0, "cumulative_injury": 1, "lethal_cold": 2, "lethal_heat": 3}
FORK = 9480
SNAPSHOT_EVERY = 50
WORKERS = max(1, min(8, mp.cpu_count()))


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def write_json(name, data):
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / (name + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    tmp.replace(CACHE / name)


def checkpoint(arm_dir):
    db = connect(arm_dir / "run.sqlite3")
    try:
        return json.loads(db.execute("SELECT data FROM checkpoint WHERE id=1").fetchone()[0])
    finally:
        db.close()


def r4(x, n=4):
    return None if x is None else round(x, n)


# ----------------------------------------------------------------------------- generations

RULE_KEYS = ("interval", "distress_bias", "growth", "neuron_chance", "weak_trace")
EDIT_KINDS = ("grow_edge", "grow_neuron", "prune_edge", "retire_neuron")


def extract_generations(arm, start=0):
    db = connect(RUNS[arm] / "run.sqlite3")
    cols = defaultdict(list)
    summaries = {g: json.loads(s) for g, s in db.execute(
        "SELECT generation, summary FROM generations WHERE generation >= ? ORDER BY generation", (start,))}
    rows = db.execute("SELECT generation, id, data FROM lineages WHERE id >= ? ORDER BY id", (f"g{start:06d}-",))
    for gen, group in groupby(rows, key=lambda r: r[0]):
        s = summaries[gen]
        es = s["score"]
        recs = [json.loads(d) for _, _, d in group]
        scores = [r["score"] for r in recs]
        n = len(scores)
        neural = [x["neural"] for x in scores if x["neural"] is not None]
        energy = [x["energy"] for x in scores if x["energy"] is not None]
        cols["gen"].append(gen)
        cols["stage"].append(s["stage"])
        cols["elite"].append(int(s["elite"].split("-")[1]))
        cols["e_survival"].append(r4(es["survival"]))
        cols["e_comfort"].append(r4(es["comfort"]))
        cols["e_excursion"].append(r4(es["excursion"], 3))
        cols["e_ticks"].append(r4(es["mean_ticks"], 2))
        cols["e_neural"].append(r4(es["neural"], 1))
        cols["e_energy"].append(r4(es["energy"], 2))
        cols["e_alive"].append(es.get("ticks_alive"))
        cols["pareto"].append(s.get("pareto_size"))
        cols["transfers"].append(s["transfer_events"])
        cols["seconds"].append(r4(s["seconds"], 3))
        cols["p_survival"].append(r4(sum(x["survival"] for x in scores) / n))
        cols["p_survival_max"].append(r4(max(x["survival"] for x in scores)))
        cols["p_full"].append(r4(sum(x["survival"] == 1 for x in scores) / n))
        cols["p_comfort"].append(r4(sum(x["comfort"] for x in scores) / n))
        cols["p_comfort_max"].append(r4(max(x["comfort"] for x in scores)))
        cols["p_excursion"].append(r4(sum(x["excursion"] for x in scores) / n, 3))
        cols["p_ticks"].append(r4(sum(x["mean_ticks"] for x in scores) / n, 2))
        cols["p_neural"].append(r4(sum(neural) / len(neural), 1) if neural else None)
        cols["p_energy"].append(r4(sum(energy) / len(energy), 2) if energy else None)
        alive = [x.get("ticks_alive") for x in scores if x.get("ticks_alive") is not None]
        cols["p_alive_max"].append(max(alive) if alive else None)
        for key in RULE_KEYS:
            cols["r_" + key].append(r4(sum(r["rule"][key] for r in recs) / n))
        edits = Counter()
        for x in scores:
            edits.update(x.get("post_exchange_edits") or {})
        for kind in EDIT_KINDS:
            cols["pe_" + kind].append(edits.get(kind, 0))
    db.close()
    return dict(cols)


def step_generations():
    out = {}
    for arm in RUNS:
        t = time.time()
        out[arm] = extract_generations(arm, FORK if arm in ("alpha", "beta") else 0)
        log(f"generations {arm}: {len(out[arm]['gen'])} rows in {time.time() - t:.1f}s")
    write_json("generations.json", out)


# ----------------------------------------------------------------------------- topology

KIND_CODE = {ASSOC: "a", INHIB: "i", DISINHIB: "d", GATE: "g"}


def gene_stats(genes):
    kinds = Counter(genes["nodes"].values())
    edges = genes["edges"]
    senses = 0
    buttons = 0
    for s, t in edges:
        if s in INPUTS:
            senses |= 1 << INPUTS.index(s)
        if t in OUTPUTS:
            buttons |= 1 << OUTPUTS.index(t)
    return {"assoc": kinds[ASSOC], "inhib": kinds[INHIB], "disinhib": kinds[DISINHIB], "gate": kinds[GATE],
            "nodes": len(genes["nodes"]), "edges": len(edges), "threshold": genes["threshold"],
            "cooldown": genes["cooldown"], "senses": senses, "buttons": buttons}


def topology_row(cols, gen, population, elite):
    stats = [gene_stats(p["genes"]) for p in population]
    es = gene_stats(elite["genes"])
    n = len(stats)
    cols["gen"].append(gen)
    for key in ("assoc", "inhib", "disinhib", "gate", "nodes", "edges", "cooldown"):
        cols["e_" + key].append(es[key])
        cols["p_" + key].append(r4(sum(s[key] for s in stats) / n, 3))
    cols["e_threshold"].append(r4(es["threshold"]))
    cols["p_threshold"].append(r4(sum(s["threshold"] for s in stats) / n))
    cols["p_threshold_min"].append(r4(min(s["threshold"] for s in stats)))
    cols["p_threshold_max"].append(r4(max(s["threshold"] for s in stats)))
    cols["p_below_half"].append(r4(sum(s["threshold"] < 0.5 for s in stats) / n, 3))
    cols["e_senses"].append(es["senses"])
    cols["e_buttons"].append(es["buttons"])
    cols["p_sense_use"].append([sum(bool(s["senses"] & (1 << i)) for s in stats) for i in range(len(INPUTS))])


def replay_topology(arm):
    """Rebuild every generation's population from the founders by re-running `breed`.

    Mirrors temper.v3.observe.recover, checking each lineage row on the way, and
    finally compares the reconstructed next population with the saved checkpoint.
    """
    import sqlite3
    config, genome, _ = arm_setup(arm)
    run = RUNS[arm]
    db = connect(run / "run.sqlite3")
    rng = random.Random(seed_for(config["seed"], "founders"))
    population = [make_profile(0, i, founder(genome, rng)) for i in range(config["population"])]
    cols = defaultdict(list)
    out = CACHE / f"elites-{arm}.sqlite3.tmp"
    out.unlink(missing_ok=True)
    edb = sqlite3.connect(out)
    edb.execute("CREATE TABLE elites(gen INTEGER PRIMARY KEY, id TEXT, profile BLOB)")
    edb.execute("CREATE TABLE snapshots(gen INTEGER PRIMARY KEY, population BLOB)")
    rows = db.execute("SELECT generation, id, data FROM lineages ORDER BY id")
    mismatches = 0
    last = -1
    for generation, group in groupby(rows, key=lambda r: r[0]):
        if generation != last + 1:
            raise ValueError(f"{arm}: lineage gap before generation {generation}")
        last = generation
        group = list(group)
        if generation % SNAPSHOT_EVERY == 0:
            edb.execute("INSERT INTO snapshots VALUES(?,?)", (generation, zlib.compress(json.dumps(
                [{k: p[k] for k in ("id", "parent", "genes", "donor")} for p in population],
                separators=(",", ":")).encode(), 6)))
        for profile, (_, name, raw) in zip(population, group, strict=True):
            record = json.loads(raw)
            if (name != profile["id"] or record["parent"] != profile["parent"]
                    or record["donor"] != profile["donor"] or record["rule"] != profile["genes"]["rule"]):
                mismatches += 1
                raise ValueError(f"{arm}: lineage mismatch at {name}")
            profile["score"] = record["score"]
        if "ticks_alive" in population[0]["score"]:
            order = endurance_order(population)
            elite = order[0]
        else:
            order = ranked(population)
            elite = max(order, key=lambda p: (p["score"]["survival"], p["score"]["comfort"]))
        topology_row(cols, generation, population, elite)
        blob = zlib.compress(json.dumps({k: elite[k] for k in ("id", "parent", "genes", "donor", "score")},
                                        separators=(",", ":")).encode(), 6)
        edb.execute("INSERT INTO elites VALUES(?,?,?)", (generation, elite["id"], blob))
        population = breed(genome, config, generation, order, elite)
        if generation % 1000 == 0:
            log(f"topology {arm}: generation {generation}")
    db.close()
    saved = checkpoint(run)["population"]
    def norm(items):
        return json.dumps([{k: p[k] for k in ("id", "parent", "genes", "donor")} for p in items], sort_keys=True)
    verified = norm(population) == norm(saved)
    edb.commit()
    edb.close()
    out.replace(CACHE / f"elites-{arm}.sqlite3")
    return arm, dict(cols), {"generations": last + 1, "verified_against_checkpoint": verified,
                             "lineage_mismatches": mismatches}


def branch_topology(arm):
    import sqlite3
    run = RUNS[arm]
    db = connect(run / "run.sqlite3")
    summaries = {g: json.loads(s) for g, s in db.execute("SELECT generation, summary FROM generations")}
    cols = defaultdict(list)
    out = CACHE / f"elites-{arm}.sqlite3.tmp"
    out.unlink(missing_ok=True)
    edb = sqlite3.connect(out)
    edb.execute("CREATE TABLE elites(gen INTEGER PRIMARY KEY, id TEXT, profile BLOB)")
    for gen, blob in db.execute("SELECT generation, json_zlib FROM evaluation_history ORDER BY generation"):
        history = json.loads(zlib.decompress(blob))
        population = history["population"]
        elite_id = summaries[gen]["elite"]
        elite = next(p for p in population if p["id"] == elite_id)
        topology_row(cols, gen, population, elite)
        lineage = json.loads(db.execute("SELECT data FROM lineages WHERE id=?", (elite_id,)).fetchone()[0])
        edb.execute("INSERT INTO elites VALUES(?,?,?)", (gen, elite_id, zlib.compress(json.dumps(
            {"id": elite_id, "parent": elite["parent"], "genes": elite["genes"], "donor": elite["donor"],
             "score": lineage["score"]}, separators=(",", ":")).encode(), 6)))
    db.close()
    edb.commit()
    edb.close()
    out.replace(CACHE / f"elites-{arm}.sqlite3")
    return arm, dict(cols), {"generations": len(cols["gen"]), "source": "evaluation_history"}


def step_topology():
    with mp.get_context("fork").Pool(4) as pool:
        jobs = [pool.apply_async(replay_topology, (arm,)) for arm in ("fixed", "plastic")]
        jobs += [pool.apply_async(branch_topology, (arm,)) for arm in ("alpha", "beta")]
        results = [j.get() for j in jobs]
    out = {arm: {"columns": cols, "check": check} for arm, cols, check in results}
    for arm, v in out.items():
        log(f"topology {arm}: {v['check']}")
    write_json("topology.json", out)


def elite_profile(arm, gen):
    import sqlite3
    db = sqlite3.connect(f"file:{CACHE / f'elites-{arm}.sqlite3'}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT profile FROM elites WHERE gen=?", (gen,)).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None
    finally:
        db.close()


# ----------------------------------------------------------------------------- controllers


def controllers():
    """Every saved controller the explorer evaluates, with the run that owns its settings."""
    fixed_cp = checkpoint(RUNS["fixed"])
    plastic_cp = checkpoint(TIMED)
    out = []
    for p in plastic_cp["archive"]:
        out.append(dict(key=p["id"], arm="plastic", kind="finalist", label=f"{p['id']} · plastic finalist",
                        profile={k: p[k] for k in ("id", "parent", "genes", "donor")}))
    for p in fixed_cp["archive"]:
        out.append(dict(key=p["id"], arm="fixed", kind="finalist", label=f"{p['id']} · fixed finalist",
                        profile={k: p[k] for k in ("id", "parent", "genes", "donor")}))
    passer = elite_profile("fixed", 8775)
    out.append(dict(key=passer["id"], arm="fixed", kind="stage3-pass", label=f"{passer['id']} · stage 3 pass",
                    profile={k: passer[k] for k in ("id", "parent", "genes", "donor")}))
    champ = fixed_cp["endurance_champion"]
    out.append(dict(key=champ["id"], arm="fixed", kind="endurance", label=f"{champ['id']} · endurance champion",
                    profile=champ))
    return out


def compact(row):
    return [row["survived"], DEATHS[row["death"]], row["ticks"], round(row["comfort"], 4),
            round(row["excursion"], 3), round(row["energy"], 2), round(row["neural_cost"], 1),
            row["presses"], int(row["transfer"]), sum(row["edits"].values())]


COMPACT_COLUMNS = ["survived", "death", "ticks", "comfort", "excursion", "energy", "neural", "presses",
                   "transfer", "edits"]


def locked_rooms(batches):
    config, _, _ = arm_setup("plastic")
    return [case for b in range(batches) for case in cases(config["seed"], "locked", b, (1, 2, 3), 1)]


def heldout_task(task):
    arm, profile, condition, start, stop = task
    config, genome, _ = arm_setup(arm)
    rooms = locked_rooms(LOCKED_BATCHES)[start:stop]
    return [compact(lifetime(genome, config, case, profile, condition)) for case in rooms]


def room_features(case, config):
    room = Room(config["room"], case, None if case.stage == 4 else config["ticks"])
    return {"warm": room.warm, "temp0": round(room.temp, 3), "ambient0": round(room.ambient, 3),
            "delay": room.delay, "power0": int(room.devices["power"]), "vent0": int(room.devices["vent"])}


def step_heldout():
    config, _, _ = arm_setup("plastic")
    rooms = locked_rooms(LOCKED_BATCHES)
    n = len(rooms)
    paired_n = PAIRED_BATCHES * 9
    ctrls = controllers()
    chunk = 9 * 24
    tasks, keys = [], []
    for b in ("idle", "random", "reference"):
        for start in range(0, n, chunk):
            tasks.append(("plastic", None, b, start, min(n, start + chunk)))
            keys.append(("baseline/" + b, "intact"))
    for c in ctrls:
        for start in range(0, n, chunk):
            tasks.append((c["arm"], c["profile"], "intact", start, min(n, start + chunk)))
            keys.append((c["key"], "intact"))
        if c["kind"] in ("finalist", "stage3-pass"):
            conditions = (("no_short_term", "no_fast_drive", "no_consolidation", "no_rewiring", "no_sharing")
                          if c["arm"] == "plastic" else
                          ("no_short_term", "no_fast_drive", "no_consolidation", "no_sharing"))
            for cond in conditions:
                for start in range(0, paired_n, chunk):
                    tasks.append((c["arm"], c["profile"], cond, start, min(paired_n, start + chunk)))
                    keys.append((c["key"], cond))
    log(f"held-out: {len(tasks)} tasks, {WORKERS} workers")
    results = defaultdict(list)
    t = time.time()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for i, rows in enumerate(pool.imap(heldout_task, tasks, chunksize=1)):
            results[keys[i]].extend(rows)
            if i % 50 == 0:
                log(f"held-out {i}/{len(tasks)} ({time.time() - t:.0f}s)")
    out_ctrls = {}
    for c in [dict(key="baseline/" + b, arm="baseline", kind="baseline", label=b) for b in
              ("idle", "random", "reference")] + ctrls:
        key = c["key"]
        entry = {"label": c["label"], "arm": c["arm"], "kind": c["kind"],
                 "intact": list(map(list, zip(*results[(key, "intact")])))}
        conds = {cond: list(map(list, zip(*rows))) for (k, cond), rows in results.items()
                 if k == key and cond != "intact"}
        if conds:
            entry["paired"] = conds
        out_ctrls[key] = entry
    # Reproduction check against the original locked evaluation totals.
    original = read(TIMED / "results.json")
    repro = {}
    for c in ctrls:
        if c["arm"] != "plastic":
            continue
        cols = dict(zip(COMPACT_COLUMNS, out_ctrls[c["key"]]["intact"]))
        tot = original["totals"][c["key"] + "/intact"]["all"]
        deaths = Counter(cols["death"])
        mine = {"n": len(cols["survived"]), "survivors": sum(cols["survived"]), "lived_ticks": sum(cols["ticks"]),
                "presses": sum(cols["presses"]), "death_cumulative_injury": deaths[1],
                "death_lethal_cold": deaths[2], "death_lethal_heat": deaths[3],
                "comfort": round(sum(cols["comfort"]), 2)}
        theirs = {k: (round(tot.get(k, 0), 2) if k == "comfort" else tot.get(k, 0)) for k in mine}
        repro[c["key"]] = {"explorer": mine, "original": theirs,
                           "exact": all(abs(mine[k] - theirs[k]) <= (0.05 if k == "comfort" else 0) for k in mine)}
    for b in ("idle", "random", "reference"):
        cols = dict(zip(COMPACT_COLUMNS, out_ctrls["baseline/" + b]["intact"]))
        tot = original["totals"]["baseline/" + b]["all"]
        repro["baseline/" + b] = {"explorer": {"survivors": sum(cols["survived"])},
                                  "original": {"survivors": tot["survivors"]},
                                  "exact": sum(cols["survived"]) == tot["survivors"]}
    log("held-out reproduction:", json.dumps({k: v["exact"] for k, v in repro.items()}))
    features = [room_features(case, config) for case in rooms]
    write_json("heldout.json", {
        "rooms": {"stage": [c.stage for c in rooms], "mode": [c.mode for c in rooms],
                  "seed": [str(c.seed) for c in rooms], "batch": [i // 9 for i in range(n)],
                  **{k: [f[k] for f in features] for k in features[0]}},
        "columns": COMPACT_COLUMNS, "deaths": ["survived", "cumulative_injury", "lethal_cold", "lethal_heat"],
        "paired_rooms": paired_n, "controllers": out_ctrls,
        "original": {"metrics": original["metrics"], "totals": original["totals"],
                     "winners": original["winners"], "batches": original["status"]["final_batches"]},
        "reproduction": repro, "computed": time.strftime("%Y-%m-%d %H:%M %Z"), "seconds": round(time.time() - t)})


# ----------------------------------------------------------------------------- endurance


def capped(arm, profile, condition, case, cap):
    config, genome, _ = arm_setup(arm)
    lo, hi = config["room"]["comfort"]
    comfort = 0
    room = None
    for room in lifetime_steps(genome, config, case, profile, condition):
        comfort += lo <= room.temp <= hi
        if room.tick >= cap:
            break
    alive = room.death is None
    return [room.tick - int(not alive), DEATHS[room.death], round(comfort / max(1, room.tick), 4), int(alive)]


def endurance_task(task):
    arm, profile, condition, seeds, cap = task
    return [capped(arm, profile, condition, Case(4, "remap", s), cap) for s in seeds]


def step_endurance():
    config, _, _ = arm_setup("fixed")
    cp = checkpoint(RUNS["fixed"])
    record = cp["endurance_best"]
    seeds = [seed_for(config["seed"], "explorer-endurance", i) for i in range(ENDURANCE_ROOMS)]
    ctrls = [dict(key="baseline/" + b, arm="fixed", profile=None, condition=b, label=b, kind="baseline")
             for b in ("idle", "random", "reference")]
    ctrls += [dict(c, condition="intact") for c in controllers()]
    tasks, keys = [], []
    for c in ctrls:
        for i in range(0, ENDURANCE_ROOMS, 10):
            tasks.append((c["arm"], c["profile"], c["condition"], seeds[i:i + 10], ENDURANCE_CAP))
            keys.append(c["key"])
        tasks.append((c["arm"], c["profile"], c["condition"], [record["seed"]], ENDURANCE_CAP))
        keys.append(c["key"] + "#record")
    results = defaultdict(list)
    t = time.time()
    log(f"endurance sweep: {len(tasks)} tasks")
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for i, rows in enumerate(pool.imap(endurance_task, tasks, chunksize=1)):
            results[keys[i]].extend(rows)
    features = [room_features(Case(4, "remap", s), config) for s in seeds]
    # Stage 4 generations from the training log.
    db = connect(RUNS["fixed"] / "run.sqlite3")
    stage4 = []
    for gen, data in db.execute("SELECT generation, data FROM lineages WHERE generation >= 8777 ORDER BY id"):
        d = json.loads(data)
        stage4.append([gen, d["trial"]["ticks_alive"], DEATHS[d["trial"]["death"]], d["trial"]["presses"],
                       round(d["trial"]["neural_cost"], 1)])
    db.close()
    write_json("endurance.json", {
        "record": {**record, "seed": str(record["seed"])}, "cap": ENDURANCE_CAP,
        "rooms": {"seed": [str(s) for s in seeds], **{k: [f[k] for f in features] for k in features[0]}},
        "record_room": {**room_features(Case(4, "remap", record["seed"]), config), "seed": str(record["seed"])},
        "columns": ["ticks_alive", "death", "comfort", "alive_at_cap"],
        "controllers": {c["key"]: {"label": c["label"], "arm": c["arm"], "kind": c["kind"],
                                   "rooms": list(map(list, zip(*results[c["key"]]))),
                                   "record_room": results[c["key"] + "#record"][0]} for c in ctrls},
        "stage4_trials": {"columns": ["gen", "ticks_alive", "death", "presses", "neural"], "rows": stage4},
        "champion": {k: cp["endurance_champion"][k] for k in ("id", "parent", "donor")},
        "seconds": round(time.time() - t)})
    log(f"endurance sweep done in {time.time() - t:.0f}s")


def step_life():
    """Replay the endurance champion in its own room through the saved record and beyond."""
    config, genome, _ = arm_setup("fixed")
    cp = checkpoint(RUNS["fixed"])
    record = cp["endurance_best"]
    champ = cp["endurance_champion"]
    case = Case(4, "remap", record["seed"])
    temps, health = array.array("f"), array.array("f")
    buttons, devices = array.array("b"), array.array("B")
    t = time.time()
    room = None
    alive_at_record = None
    for room in lifetime_steps(genome, config, case, champ):
        temps.append(room.temp)
        health.append(room.health)
        buttons.append(-1 if room.last_click is None else room.last_click)
        devices.append(device_mask(room.devices))
        if room.tick == record["ticks_alive"]:
            alive_at_record = room.death is None
        if room.tick % 50000 == 0:
            log(f"champion life: tick {room.tick:,} ({time.time() - t:.0f}s)")
        if room.tick >= LIFE_EXTEND:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "life.bin.tmp", "wb") as f:
        for arr in (temps, health, buttons, devices):
            arr.tofile(f)
    (CACHE / "life.bin.tmp").replace(CACHE / "life.bin")
    write_json("life.json", {
        "id": champ["id"], "seed": str(record["seed"]), "ticks": len(temps), "record": record["ticks_alive"],
        "alive_at_record": alive_at_record, "death": room.death, "died_at": room.tick if room.death else None,
        "extended_to": LIFE_EXTEND, "layout": ["f32 temperature", "f32 health", "i8 button", "u8 devices"],
        "mapping_initial": Room(config["room"], case, None).mapping, "remap_tick": 48,
        "seconds": round(time.time() - t)})
    log(f"champion life: {len(temps):,} ticks, death={room.death}, {time.time() - t:.0f}s")


# ----------------------------------------------------------------------------- summary


def run_meta(arm, path):
    status = read(path / "status.json")
    cp = checkpoint(path)
    return {"arm": arm, "path": str(path.relative_to(RUNS["fixed"].parents[1])), "config": read(path / "config.json"),
            "status": status, "promotions": cp["promotions"], "mastered": cp["mastered"],
            "generations": cp["generation"], "phase": cp["phase"],
            "archive": [{"id": p["id"], "score": p["score"], "genes": p["genes"], "donor": p["donor"],
                         "parent": p["parent"]} for p in cp["archive"]]}


def step_summary():
    fixed_cp = checkpoint(RUNS["fixed"])
    out = {"runs": {arm: run_meta(arm, RUNS[arm]) for arm in RUNS}, "timed": run_meta("plastic-timed", TIMED)}
    out["runs"]["alpha"]["fork"] = read(RUNS["alpha"] / "fork.json")["generation"]
    out["runs"]["beta"]["fork"] = read(RUNS["beta"] / "fork.json")["generation"]
    out["champion"] = fixed_cp["endurance_champion"]
    out["champion_record"] = {**fixed_cp["endurance_best"], "seed": str(fixed_cp["endurance_best"]["seed"])}
    out["passer"] = elite_profile("fixed", 8775)
    out["preflight"] = read(RUNS["fixed"] / "preflight.json")
    out["genome"] = read(RUNS["fixed"] / "genome.json")
    out["senses"] = list(SENSES)
    out["devices"] = list(DEVICES)
    out["built"] = time.strftime("%Y-%m-%d %H:%M %Z")
    write_json("summary.json", out)


def self_check():
    """The instrumented simulator must reproduce the canonical lifetime exactly."""
    ctrls = controllers()
    picks = [ctrls[0], ctrls[2], ctrls[-1]]
    for c in picks:
        config, genome, _ = arm_setup(c["arm"])
        for case in cases(config["seed"], "locked", 3, (1, 2, 3), 1)[::2]:
            for cond in ("intact", "no_short_term"):
                a = lifetime(genome, config, case, c["profile"], cond)
                b = simulate(genome, config, case, c["profile"], cond)
                for k in ("survived", "death", "ticks", "comfort", "excursion", "energy", "neural_cost", "presses"):
                    if a[k] != b[k]:
                        raise AssertionError(f"simulate diverges on {k} for {c['key']} {case} {cond}")
    log("self-check: instrumented simulator matches lifetime()")


# ----------------------------------------------------------------------------- regression baseline


def step_regression():
    """The ridge-regression controller from temper/regression.py on the explorer's rooms."""
    from temper.regression import episode
    from sim import REGRESSION, regression_feature_names, regression_model, simulate_regression
    model = regression_model()
    config, weights = model["config"], model["weights"]
    t = time.time()
    rooms = locked_rooms(LOCKED_BATCHES)
    rows, actions = [], [0] * 6
    for case in rooms:
        r = simulate_regression(case, detail=False)
        actions = [a + b for a, b in zip(actions, r["action_counts"])]
        rows.append(compact(r))
    # The canonical episode() and the saved cases must agree with the instrumented loop.
    saved = [json.loads(line) for line in (REGRESSION / "cases.jsonl").read_text().splitlines()]
    keys = ("survived", "ticks", "comfort", "excursion", "energy", "presses", "death")
    mismatched = 0
    for i, ref in enumerate(saved):
        _, canon = episode(config, rooms[i], weights)
        mine = dict(zip(COMPACT_COLUMNS, rows[i]))
        if any(canon[k] != ref[k] for k in keys) or ref["seed"] != rooms[i].seed:
            mismatched += 1
        elif (mine["survived"] != ref["survived"] or mine["ticks"] != ref["ticks"] or mine["presses"] != ref["presses"]
              or abs(mine["comfort"] - ref["comfort"]) > 1e-4 or DEATHS[ref["death"]] != mine["death"]):
            mismatched += 1
    log(f"regression: {len(rooms)} held-out rooms, {mismatched} mismatches vs saved cases.jsonl")
    # Experience the regression saw while fitting: random exploration on the selection split.
    explore = {"episodes": 0, "ticks": 0, "survived": 0}
    for batch in range(model["training_batches"]):
        for case in cases(config["seed"], "selection", batch, (1, 2, 3), 1):
            _, r = episode(config, case)
            explore["episodes"] += 1
            explore["ticks"] += r["ticks"]
            explore["survived"] += r["survived"]
    # Experience the evolutionary arms used (selection lifetimes; validation excluded).
    gens = json.loads((CACHE / "generations.json").read_text())
    evo = {}
    for arm in ("fixed", "plastic"):
        g = gens[arm]
        cfg = read(RUNS[arm] / "config.json")
        trials = 3 * cfg["selection_repeats"]
        ticks = lifetimes = 0
        for stage, mean_ticks, alive in zip(g["stage"], g["p_ticks"], g["p_alive_max"]):
            if stage < 4:
                ticks += cfg["population"] * trials * mean_ticks
                lifetimes += cfg["population"] * trials
            else:
                ticks += cfg["population"] * mean_ticks
                lifetimes += cfg["population"]
        hours = sum(s or 0 for s in g["seconds"]) / 3600
        evo[arm] = {"lifetimes": lifetimes, "ticks": round(ticks), "compute_hours": round(hours, 2), "generations": len(g["gen"])}
    # Stage 4: the same fresh rooms as the endurance sweep, plus the record room.
    seeds = [seed_for(read(RUNS["fixed"] / "config.json")["seed"], "explorer-endurance", i) for i in range(ENDURANCE_ROOMS)]
    record_seed = checkpoint(RUNS["fixed"])["endurance_best"]["seed"]
    s4 = []
    for s in seeds + [record_seed]:
        r = simulate_regression(Case(4, "remap", s), max_ticks=ENDURANCE_CAP, detail=False)
        s4.append([r["ticks_alive"], DEATHS[r["death"]], round(r["comfort"], 4), int(not r["ended"])])
    write_json("regression.json", {
        "method": model["method"], "training_batches": model["training_batches"],
        "features": regression_feature_names(), "actions": ["wait"] + [f"button {i}" for i in range(5)],
        "weights": [[round(w, 5) for w in row] for row in weights], "gamma": 0.9,
        "reward": "1 per tick, +1 when comfortable, −10 on death", "columns": COMPACT_COLUMNS,
        "intact": list(map(list, zip(*rows))), "action_counts": actions,
        "reproduction": {"rooms": len(saved), "mismatched": mismatched, "original": read(REGRESSION / "results.json")["all"]},
        "exploration": explore, "evolution": evo,
        "stage4": {"columns": ["ticks_alive", "death", "comfort", "alive_at_cap"], "rooms": list(map(list, zip(*s4[:-1]))),
                   "record_room": s4[-1], "cap": ENDURANCE_CAP},
        "seconds": round(time.time() - t, 1)})
    log(f"regression done in {time.time() - t:.0f}s")


# ----------------------------------------------------------------------------- sensory muting

MUTE_CONTROLLERS = ("g003612-000", "g003498-004", "g000525-005", "g008833-018")


def mute_task(task):
    arm, profile, sense, start, stop = task
    config, genome, _ = arm_setup(arm)
    rooms = locked_rooms(PAIRED_BATCHES)[start:stop]
    mute = () if sense is None else (sense,)
    return [compact(simulate(genome, config, case, profile, "intact", detail=False, mute=mute)) for case in rooms]


def step_mute():
    """Silence one sensory port at a time on the paired held-out rooms."""
    ctrls = {c["key"]: c for c in controllers()}
    n = PAIRED_BATCHES * 9
    chunk = 216
    tasks, keys = [], []
    for key in MUTE_CONTROLLERS:
        c = ctrls[key]
        for sense in [None, *range(len(SENSES))]:
            for start in range(0, n, chunk):
                tasks.append((c["arm"], c["profile"], sense, start, min(n, start + chunk)))
                keys.append((key, sense))
    results = defaultdict(list)
    t = time.time()
    log(f"mute: {len(tasks)} tasks")
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for i, rows in enumerate(pool.imap(mute_task, tasks, chunksize=1)):
            results[keys[i]].extend(rows)
            if i % 40 == 0:
                log(f"mute {i}/{len(tasks)} ({time.time() - t:.0f}s)")
    H = json.loads((CACHE / "heldout.json").read_text())
    out = {}
    for key in MUTE_CONTROLLERS:
        base = list(map(list, zip(*results[(key, None)])))
        ref = [col[:n] for col in H["controllers"][key]["intact"]]
        assert base == ref, f"muting nothing must reproduce the held-out rows for {key}"
        out[key] = {"label": ctrls[key]["label"], "arm": ctrls[key]["arm"], "intact": base,
                    "muted": {SENSES[s]: list(map(list, zip(*results[(key, s)]))) for s in range(len(SENSES))}}
    write_json("mute.json", {"rooms": n, "columns": COMPACT_COLUMNS, "senses": list(SENSES), "controllers": out,
                             "seconds": round(time.time() - t)})
    log(f"mute done in {time.time() - t:.0f}s")


STEPS = {"generations": (step_generations, "generations.json"), "topology": (step_topology, "topology.json"),
         "summary": (step_summary, "summary.json"), "life": (step_life, "life.json"),
         "heldout": (step_heldout, "heldout.json"), "endurance": (step_endurance, "endurance.json"),
         "regression": (step_regression, "regression.json"), "mute": (step_mute, "mute.json")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(STEPS))
    parser.add_argument("--force", nargs="*", default=[])
    a = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    order = a.only or list(STEPS)
    for name in order:
        fn, product = STEPS[name]
        if (CACHE / product).exists() and name not in a.force and "all" not in a.force:
            log(f"skip {name} ({product} exists)")
            continue
        if name in ("heldout", "endurance"):
            self_check()
        log(f"start {name}")
        t = time.time()
        fn()
        log(f"done {name} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
