"""One lifetime and common-room comparisons. Evaluation never changes a blueprint."""

import random
from collections import Counter
from dataclasses import asdict

from .brain import Brain
from .room import Room, reference_action, seed_for

INTERVENTIONS = ("intact", "no_short_term", "no_fast_drive", "no_consolidation", "no_rewiring", "no_sharing")
BASELINES = ("idle", "random", "reference")


def lifetime(genome, config, case, profile, condition="intact", record=False):
    simulation = lifetime_steps(genome, config, case, profile, condition, record)
    while True:
        try:
            next(simulation)
        except StopIteration as end:
            return end.value


def lifetime_steps(genome, config, case, profile, condition="intact", record=False):
    horizon = None if case.stage == 4 else config["ticks"]
    room = Room(config["room"], case, horizon)
    controller_rng = random.Random(seed_for(case.seed, "random_buttons"))
    brain = None
    if condition in INTERVENTIONS:
        brain = Brain(genome, profile["genes"], config["brain"], case.seed, condition)
    elif condition not in BASELINES:
        raise ValueError(f"unknown intervention {condition}")
    donor = profile.get("donor") if profile else None
    transferred = False
    after = Counter()
    comfort = presses = 0
    excursions = 0.0
    trace = []
    while not room.done:
        observation = room.observe()
        if brain is not None:
            if room.tick == room.remap_tick:
                transferred = brain.receive(donor)
            action = brain.act(observation, room.impairment, len(room.mapping), room.tick)
            if transferred:
                after.update(kind for kind, _ in brain.edit_log)
        elif condition == "reference":
            action = reference_action(room)
        elif condition == "random":
            action = controller_rng.choice([None, *range(len(room.mapping))])
        else:
            action = None
        room.step(action)
        lo, hi = config["room"]["comfort"]
        comfort += lo <= room.temp <= hi
        excursions += max(lo - room.temp, room.temp - hi, 0)
        presses += action is not None
        if record:
            row = {"tick": room.tick, "temperature": room.temp, "health": room.health,
                   "impairment": room.impairment, "senses_before": observation, "button": action,
                   "energy": room.energy, "devices": dict(room.devices), "death": room.death}
            if brain is not None:
                synapses = brain.net.memory.synapses.values()
                row.update(neurons=len(brain.net.neurons), edges=len(brain.net.connections),
                           trace_sum=sum(m.trace for m in synapses),
                           weight_sum=sum(m.weight for m in synapses), edits=list(brain.edit_log),
                           donor=donor["id"] if transferred else None)
            trace.append(row)
        yield room
    counts = dict(brain.counts) if brain is not None else {}
    cost = sum(value * config["brain"]["cost"][name] for name, value in counts.items())
    result = {**asdict(case), "survived": int(room.death is None), "death": room.death,
              "ticks": room.tick, "comfort": comfort / (horizon or room.tick), "excursion": excursions / room.tick,
              "resources": counts, "neural_cost": cost, "energy": room.energy, "presses": presses,
              "edits": dict(brain.edit_counts) if brain is not None else {},
              "transfer": transferred, "post_exchange_edits": dict(after)}
    if case.stage == 4:
        result["ticks_alive"] = room.tick - int(room.death is not None)
        result["survived"] = int(result["ticks_alive"] >= 100)
    if record:
        result["trace"] = trace
    return result


def totals(rows):
    """Additive quantities let the final evaluation checkpoint after each matched batch."""
    sums = Counter()
    for row in rows:
        sums.update(n=1, survivors=row["survived"], comfort=row["comfort"], excursion=row["excursion"],
                    lived_ticks=row["ticks"], transfers=int(row["transfer"]), presses=row["presses"])
        if row["survived"]:
            sums.update(neural=row["neural_cost"], energy=row["energy"])
            for key, value in row["resources"].items():
                sums["resource_" + key] += value
        if row["death"]:
            sums["death_" + row["death"]] += 1
        for key, value in row["post_exchange_edits"].items():
            sums["post_" + key] += value
    return sums


def metrics(sums):
    n, survivors = sums["n"], sums["survivors"]
    return {"trials": n, "survival": survivors / n, "comfort": sums["comfort"] / n,
            "excursion": sums["excursion"] / n, "mean_ticks": sums["lived_ticks"] / n,
            "neural": sums.get("neural", 0) / survivors if survivors else None,
            "energy": sums.get("energy", 0) / survivors if survivors else None,
            "transfers": sums["transfers"], "post_exchange_edits":
                {k[5:]: v for k, v in sums.items() if k.startswith("post_")}}


def objectives(score):
    # Only full-suite survivors earn efficiency credit on the identical set of cases.
    full = score["survival"] == 1
    return (score["survival"], score["comfort"],
            1 / (1 + score["neural"]) if full else 0,
            1 / (1 + score["energy"]) if full else 0)


def dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def layers(items):
    scores = {p["id"]: objectives(p["score"]) for p in items}
    remaining = list(items)
    while remaining:
        front = [p for p in remaining if not any(dominates(scores[q["id"]], scores[p["id"]])
                                                  for q in remaining)]
        yield front
        removed = {p["id"] for p in front}
        remaining = [p for p in remaining if p["id"] not in removed]


def spread(front):
    """NSGA-II crowding distance preserves extremes within a bounded archive."""
    distance = Counter()
    for i in range(4):
        ordered = sorted(front, key=lambda p: objectives(p["score"])[i])
        values = [objectives(p["score"])[i] for p in ordered]
        span = values[-1] - values[0]
        if span == 0:
            continue
        distance[ordered[0]["id"]] = distance[ordered[-1]["id"]] = float("inf")
        for j in range(1, len(front) - 1):
            distance[ordered[j]["id"]] += (values[j+1] - values[j-1]) / span
    return sorted(front, key=lambda p: (-distance[p["id"]], p["id"]))


def ranked(items):
    return [p for front in layers(items) for p in spread(front)]
