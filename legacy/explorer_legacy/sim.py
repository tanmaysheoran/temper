"""Instrumented lifetimes for the explorer.

`simulate` mirrors temper.v3.trials.lifetime_steps tick for tick (the build step
asserts equality against `lifetime`), and additionally records spikes, senses,
ambient temperature and device state so the browser can draw rasters.
"""

import json
import math
import random
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path

from temper import validate_genome
from temper.v3.brain import Brain, INPUTS, OUTPUTS
from temper.v3.room import DEVICES, SENSES, Case, Room, reference_action, seed_for
from temper.v3.trials import BASELINES, INTERVENTIONS

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "fixed": ROOT / "runs/v3-fixed-wiring-eight-hour",
    "plastic": ROOT / "runs/v3-eight-hour",
    "alpha": ROOT / "runs/v3-eight-hour/branches/alpha",
    "beta": ROOT / "runs/v3-eight-hour/branches/beta",
}
TIMED = ROOT / "runs/v3-eight-hour/timed-evaluation"
CACHE = Path(__file__).resolve().parent / ".cache"
DEVICE_BITS = {name: 1 << i for i, name in enumerate(DEVICES)}


def read(path):
    return json.loads(Path(path).read_text())


def connect(path):
    return sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=15)


@lru_cache(maxsize=None)
def arm_setup(arm):
    run = RUNS[arm]
    config = read(run / "config.json")
    raw = read(run / "genome.json")
    return config, validate_genome(raw), raw


def device_mask(devices):
    return sum(bit for name, bit in DEVICE_BITS.items() if devices[name])


def sense_mask(observation):
    return sum(1 << i for i, value in enumerate(observation) if value)


def ambient_now(room):
    ambient = room.ambient
    if room.case.stage >= 2:
        ambient += 6 * math.sin(room.phase + room.tick * 0.09)
    return ambient


def simulate(genome, config, case, profile, condition="intact", max_ticks=None, detail=True, mute=()):
    """One lifetime, recorded per tick. Stops early at `max_ticks` (stage 4 has no horizon)."""
    horizon = None if case.stage == 4 else config["ticks"]
    room = Room(config["room"], case, horizon)
    controller_rng = random.Random(seed_for(case.seed, "random_buttons"))
    brain = None
    if condition in INTERVENTIONS:
        brain = Brain(genome, profile["genes"], config["brain"], case.seed, condition)
    elif condition not in BASELINES:
        raise ValueError(f"unknown condition {condition}")
    donor = profile.get("donor") if profile else None
    transferred = False
    after = Counter()
    comfort = presses = 0
    excursions = 0.0
    lo, hi = config["room"]["comfort"]

    names, index = [], {}

    def ident(name):
        if name not in index:
            index[name] = len(names)
            names.append(name)
        return index[name]

    fired_tick = set()
    if brain is not None:
        for name in brain.net.neurons:
            ident(name)
        original_pulse = brain.pulse

        def pulse(impairment):
            out = original_pulse(impairment)
            for name, neuron in brain.net.neurons.items():
                if neuron.firing:
                    fired_tick.add(name)
            return out

        brain.pulse = pulse

    rows = []
    mappings = [{"tick": 0, "mapping": list(room.mapping)}]
    initial = {"temperature": room.temp, "ambient": ambient_now(room), "devices": device_mask(room.devices),
               "delay": room.delay, "warm": room.warm}
    while not room.done and (max_ticks is None or room.tick < max_ticks):
        observation = room.observe()
        if mute:  # silence the chosen sensory ports (the room itself is unchanged)
            observation = tuple(bool(v) and i not in mute for i, v in enumerate(observation))
        ambient = ambient_now(room)
        edits = []
        fired_tick.clear()
        if brain is not None:
            if room.tick == room.remap_tick:
                transferred = brain.receive(donor)
            action = brain.act(observation, room.impairment, len(room.mapping), room.tick)
            edits = [[kind, list(ends)] for kind, ends in brain.edit_log]
            if transferred:
                after.update(kind for kind, _ in brain.edit_log)
        elif condition == "reference":
            action = reference_action(room)
        elif condition == "random":
            action = controller_rng.choice([None, *range(len(room.mapping))])
        else:
            action = None
        impairment = room.impairment
        before = room.mapping.copy()
        room.step(action)
        comfort += lo <= room.temp <= hi
        excursions += max(lo - room.temp, room.temp - hi, 0)
        presses += action is not None
        if room.mapping != before:
            mappings.append({"tick": room.tick, "mapping": list(room.mapping)})
        if detail:
            row = [room.tick, round(room.temp, 4), round(room.health, 4), round(impairment, 4),
                   -1 if action is None else action, device_mask(room.devices), sense_mask(observation),
                   round(ambient, 3), round(room.energy, 3)]
            if brain is not None:
                synapses = brain.net.memory.synapses.values()
                row += [len(brain.net.neurons), len(brain.net.connections),
                        round(sum(m.trace for m in synapses), 4), round(sum(m.weight for m in synapses), 4),
                        sorted(ident(n) for n in fired_tick), edits]
            rows.append(row)
    counts = dict(brain.counts) if brain is not None else {}
    cost = sum(value * config["brain"]["cost"][name] for name, value in counts.items())
    ended = room.done
    result = {"stage": case.stage, "mode": case.mode, "seed": case.seed, "condition": condition,
              "survived": int(room.death is None), "death": room.death, "ticks": room.tick,
              "comfort": comfort / (horizon or room.tick) if room.tick else 0,
              "excursion": excursions / room.tick if room.tick else 0,
              "resources": counts, "neural_cost": cost, "energy": room.energy, "presses": presses,
              "edits": dict(brain.edit_counts) if brain is not None else {},
              "transfer": transferred, "post_exchange_edits": dict(after), "ended": ended,
              "remap_tick": room.remap_tick if case.mode == "remap" else None}
    if case.stage == 4:
        result["ticks_alive"] = room.tick - int(room.death is not None)
        result["survived"] = int(result["ticks_alive"] >= 100)
    if detail:
        result.update(
            columns=["tick", "temperature", "health", "impairment", "button", "devices", "senses",
                     "ambient", "energy"] + (["neurons", "edges", "trace_sum", "weight_sum", "spikes", "edits"]
                                             if brain is not None else []),
            rows=rows, neurons=names,
            neuron_types={n: brain.net.neurons[n].type_id if n in brain.net.neurons else "retired"
                          for n in names} if brain is not None else {},
            mappings=mappings, initial=initial, senses=list(SENSES), devices=list(DEVICES),
            comfort_band=config["room"]["comfort"], safe_band=config["room"]["safe"],
            lethal=config["room"]["lethal"])
    return result


REGRESSION = ROOT / "runs/v3-regression-only"


@lru_cache(maxsize=None)
def regression_model():
    return read(REGRESSION / "model.json")


def regression_feature_names():
    return (["bias (always on)", "five-button panel (stage 3+)", "impaired (health < 100%)"]
            + [f"now: {s}" for s in SENSES] + [f"previous tick: {s}" for s in SENSES])


def simulate_regression(case, max_ticks=None, detail=True, model=None):
    """Mirror of temper.regression.episode with fitted weights, recorded per tick.

    The greedy policy scores six actions (wait, then buttons 0–4) with one linear
    model each and takes the first maximum. Stage 4 rooms run without a horizon.
    """
    from temper.regression import features
    model = model or regression_model()
    config, weights = model["config"], model["weights"]
    horizon = None if case.stage == 4 else config["ticks"]
    room = Room(config["room"], case, horizon)
    previous = (False,) * len(room.observe())
    lo, hi = config["room"]["comfort"]
    comfort = presses = 0
    excursion = 0.0
    counts = [0] * 6
    rows = []
    mappings = [{"tick": 0, "mapping": list(room.mapping)}]
    initial = {"temperature": room.temp, "ambient": ambient_now(room), "devices": device_mask(room.devices),
               "delay": room.delay, "warm": room.warm}
    while not room.done and (max_ticks is None or room.tick < max_ticks):
        active = features(room, previous)
        observation = room.observe()
        previous = observation
        actions = range(len(room.mapping) + 1)
        scores = [sum(weights[a][i] for i in active) for a in actions]
        action = max(actions, key=lambda a: scores[a])
        ambient = ambient_now(room)
        impairment = room.impairment
        before = room.mapping.copy()
        room.step(action - 1 if action else None)
        comfort += lo <= room.temp <= hi
        excursion += max(lo - room.temp, room.temp - hi, 0)
        presses += bool(action)
        counts[action] += 1
        if room.mapping != before:
            mappings.append({"tick": room.tick, "mapping": list(room.mapping)})
        if detail:
            rows.append([room.tick, round(room.temp, 4), round(room.health, 4), round(impairment, 4),
                         action - 1 if action else -1, device_mask(room.devices), sense_mask(observation),
                         round(ambient, 3), round(room.energy, 3), [round(s, 3) for s in scores]])
    result = {"stage": case.stage, "mode": case.mode, "seed": case.seed, "condition": "regression",
              "survived": int(room.death is None), "death": room.death, "ticks": room.tick,
              "comfort": comfort / (horizon or max(1, room.tick)), "excursion": excursion / max(1, room.tick),
              "resources": {}, "neural_cost": 0, "energy": room.energy, "presses": presses, "edits": {},
              "transfer": False, "post_exchange_edits": {}, "ended": room.done, "action_counts": counts,
              "remap_tick": room.remap_tick if case.mode == "remap" else None}
    if case.stage == 4:
        result["ticks_alive"] = room.tick - int(room.death is not None)
        result["survived"] = int(result["ticks_alive"] >= 100)
    if detail:
        result.update(
            columns=["tick", "temperature", "health", "impairment", "button", "devices", "senses", "ambient",
                     "energy", "q"],
            rows=rows, neurons=[], neuron_types={}, mappings=mappings, initial=initial, senses=list(SENSES),
            devices=list(DEVICES), comfort_band=config["room"]["comfort"], safe_band=config["room"]["safe"],
            lethal=config["room"]["lethal"], q_labels=["wait"] + [f"button {i}" for i in range(5)])
    return result


def headline(genome, config, case, profile, condition="intact", cap=None):
    """Fast, unrecorded lifetime with an optional tick cap (for stage 4 sweeps)."""
    result = simulate(genome, config, case, profile, condition, max_ticks=cap, detail=False)
    return result


__all__ = ["simulate", "headline", "arm_setup", "RUNS", "TIMED", "CACHE", "read", "connect",
           "INPUTS", "OUTPUTS", "SENSES", "DEVICES", "Case", "seed_for"]
