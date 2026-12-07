"""Freeze both controllers, lock one new room, and replay both trajectories."""
import csv
import gzip
import hashlib
import io
import os
import secrets
import shlex
import struct
import tempfile
from pathlib import Path

import numpy as np

from temper import validate_genome
from temper.v3.evolution import atomic_json
from temper.v3.room import Case, DEVICES, Room, seed_for
from temper.v3.run import read
from temper.v3.trials import lifetime_steps
from . import model
from .train import ARCHIVE, HISTORICAL_STAGES, ROOT, digest, writer


def historical():
    config = read(ARCHIVE / "config.json")
    snapshot = read(ARCHIVE / "endurance-champion.json")
    genome = validate_genome(read(ARCHIVE / "genome.json"))
    return config, snapshot, genome


def verify_record():
    config, snapshot, genome = historical()
    record = snapshot["record"]
    case = Case(4, "remap", record["seed"])
    sha = hashlib.sha256()
    for room in lifetime_steps(genome, config, case, snapshot["profile"]):
        bits = sum(1 << i for i, device in enumerate(DEVICES) if room.devices[device])
        button = -1 if room.last_click is None else room.last_click
        sha.update(struct.pack("<ffbB", room.temp, room.health, button, bits))
        if room.tick >= record["ticks_alive"]:
            break
    if room.tick != record["ticks_alive"] or room.death is not None:
        raise ValueError("the champion did not reproduce its archived endurance record")
    # SHA-256 of the original explorer record, packed one <ffbB row per tick.
    if sha.hexdigest() != "b77942e999b9a41756e5fcf180c038400957145bc71421afc7f4970ed15bae0c":
        raise ValueError("champion trajectory differs from the historical reference")
    return dict(record, alive=True, trajectory_sha256=sha.hexdigest())


def frozen_inputs(directory):
    training = read(directory / "training.json")
    if training["completed"] != sum(n for _, n in HISTORICAL_STAGES):
        raise ValueError("the full historical training schedule must finish before testing")
    policy_hash = digest(directory / "policy.npz")
    if policy_hash != training["policy_sha256"]:
        raise ValueError("the frozen policy checksum differs from the training record")
    sources = [Path(model.__file__), ROOT / "temper/v3/room.py", ARCHIVE / "config.json",
               ARCHIVE / "genome.json", ARCHIVE / "endurance-champion.json"]
    for path in sources:
        if training["protocol"]["source"][path.name] != digest(path):
            raise ValueError(f"{path.name} differs from the training record")
    temper_sources = ["v3/brain", "v3/trials", "network", "genome", "memory"]
    return dict(policy_sha256=policy_hash, champion_sha256=digest(sources[-1]),
                temper_sources={p: digest(ROOT / "temper" / (p + ".py")) for p in temper_sources})


def fresh_seed():
    # V3 generated every training and evaluation seed as an unsigned 64-bit
    # integer. A separate seed range gives a new case with identical room physics.
    return (1 << 64) | secrets.randbits(64)


def rnn_steps(weights, config, case):
    room = Room(config["room"], case, None)
    rng = np.random.default_rng(seed_for(case.seed, "v31-frozen-policy"))
    hidden = np.zeros((1, model.HIDDEN))
    wait = np.zeros(1, dtype=int)
    while not room.done:
        hidden, wait, action, _ = model.policy(weights, [room.observe()], hidden,
                                                np.array([room.impairment]), wait,
                                                len(room.mapping), rng)
        button = int(action[0])
        room.step(None if button < 0 else button)
        yield room


def trace(rooms, path, cap):
    comfortable = presses = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as output:
            rows = csv.writer(output, lineterminator="\n")
            rows.writerow(("tick", "button", "temperature", "health", "energy", *DEVICES, "death"))
            for room in rooms:
                lo, hi = room.cfg["comfort"]
                comfortable += lo <= room.temp <= hi
                presses += room.last_click is not None
                rows.writerow((room.tick, room.last_click, room.temp, room.health, room.energy,
                               *(int(room.devices[name]) for name in DEVICES), room.death))
                if room.tick == cap:
                    break
    os.replace(tmp, path)
    return dict(ticks_alive=room.tick - int(room.death is not None), observed_ticks=room.tick,
                end=room.death or "alive at cutoff", comfortable_ticks=comfortable,
                comfort_fraction=comfortable / room.tick, energy=room.energy, presses=presses)


def first_action_difference(directory, room):
    with gzip.open(directory / "rnn.csv.gz", "rt") as a, gzip.open(directory / "temper.csv.gz", "rt") as b:
        for ann, temper in zip(csv.DictReader(a), csv.DictReader(b)):
            if ann["button"] != temper["button"]:
                tick = int(ann["tick"])
                # Room.step applies the command before rotating the mapping at tick 48.
                mapping = room.mapping if tick <= room.remap_tick else room.next_mapping
                def describe(button):
                    return f"pressed button {button} ({mapping[int(button)]})" if button else "waited"
                return dict(tick=tick, rnn=describe(ann["button"]), temper=describe(temper["button"]))
    return None


def run_pair(directory, destination, lock):
    config, snapshot, genome = historical()
    case = Case(4, "remap", int(lock["room_seed"]))
    cap = snapshot["record"]["ticks_alive"]
    initial = Room(config["room"], case, None)
    with np.load(directory / "policy.npz", allow_pickle=False) as saved:
        weights = {k: saved[k] for k in ("cell", "head")}
    streams = {"rnn": rnn_steps(weights, config, case),
               "temper": lifetime_steps(genome, config, case, snapshot["profile"])}
    outcomes = {name: trace(steps, destination / (name + ".csv.gz"), cap)
                for name, steps in streams.items()}
    lengths = [outcomes[k]["ticks_alive"] for k in ("rnn", "temper")]
    winner = "draw" if lengths[0] == lengths[1] else max(outcomes, key=lambda k: outcomes[k]["ticks_alive"])
    return dict(room_seed=lock["room_seed"], stage=4, mode="remap", cap=cap,
                initial_temperature=initial.temp, initial_devices=initial.devices,
                initial_mapping=initial.mapping, remap_tick=initial.remap_tick,
                next_mapping=initial.next_mapping, champion=snapshot["record"]["id"],
                winner=winner, outcomes=outcomes, first_different_action=first_action_difference(destination, initial))


def report(result, training, directory):
    outcomes = result["outcomes"]
    winner = {"rnn": "The recurrent ANN lived longer", "temper": "The Temper champion lived longer",
              "draw": "Both controllers survived the same number of ticks"}[result["winner"]]
    lines = ["# V3.1 endurance matchup", "", f"{winner} in the single unseen stage-4 room.",
             "", "| Controller | Ticks alive | End of run | Ticks in comfort | Device energy | Button presses |",
             "|---|---:|---|---:|---:|---:|"]
    for key, name in (("rnn", "Recurrent ANN"), ("temper", f"Temper `{result['champion']}`")):
        row = outcomes[key]
        lines.append(f"| {name} | {row['ticks_alive']:,} | {row['end'].replace('_', ' ')} "
                     f"| {row['comfortable_ticks']:,} / {row['observed_ticks']:,} "
                     f"({row['comfort_fraction']:.1%}) | {row['energy']:,.2f} | {row['presses']:,} |")
    first = result["first_different_action"]
    if first:
        lines += ["", f"The first action difference came on tick {first['tick']}, when the ANN {first['rnn']} "
                  f"and Temper {first['temper']}."]
    lines += ["", f"The room seed was `{result['room_seed']}`. Both controllers started at "
              f"{result['initial_temperature']:.2f} °C with identical devices and weather. The panel "
              f"remapped at tick {result['remap_tick']}. The common cutoff was {result['cap']:,} ticks. "
              "A fatal tick contributes to observed time and energy. Only completed living ticks count toward endurance.",
              "", "## Training", "",
              "The ANN trained by on-policy actor–critic updates on the original V3 selection rooms. "
              "Twenty rollouts shared the policy in each generation. The frozen ANN continued sampling "
              "from its learned action distribution using a fixed random stream for this room. Temper ran "
              "its saved fixed-wiring circuit with its native synaptic dynamics.",
              "", "| Stage | Generations | Rollouts | Room ticks | Reached cutoff |",
              "|---|---:|---:|---:|---:|"]
    for i, row in enumerate(training["stages"], 1):
        lines.append(f"| {i} | {row['generations']:,} | {row['rooms']:,} | {row['ticks']:,} "
                     f"| {row['survived_to_cap']:,} |")
    lines += ["", f"Training took {training['seconds'] / 60:.1f} minutes. The comparison covers one "
              "trained policy, one historical champion and one new room.",
              "", "## Reproduce the matchup", "", "From the repository root, run", "",
              "```sh", f"python3 -m temper.v31 replay {shlex.quote(os.path.relpath(directory))}", "```", "",
              "The replay checks both outcomes and every tick against the saved compressed CSV traces.",
              "", "[Room and outcome details](match.json) · [Frozen weights](policy.npz) · "
              "[ANN trace](rnn.csv.gz) · [Temper trace](temper.csv.gz)", ""]
    return "\n".join(lines)


def compare(directory):
    with writer(directory):
        identity = frozen_inputs(directory)
        lock_path = directory / "match-lock.json"
        result_path = directory / "match.json"
        if result_path.exists() and not lock_path.exists():
            raise ValueError("existing matchup has lost its seed lock")
        if lock_path.exists():
            lock = read(lock_path)
            if lock["controllers"] != identity:
                raise ValueError("the controllers differ from the locked matchup")
        else:
            lock = dict(controllers=identity, room_seed=str(fresh_seed()))
            atomic_json(lock_path, lock)
        if result_path.exists():
            result = replay(directory)
        else:
            result = run_pair(directory, directory, lock)
            atomic_json(result_path, result)
        report_tmp = directory / "report.md.tmp"
        report_tmp.write_text(report(result, read(directory / "training.json"), directory))
        os.replace(report_tmp, directory / "report.md")
        return result


def replay(directory):
    lock = read(directory / "match-lock.json")
    if frozen_inputs(directory) != lock["controllers"]:
        raise ValueError("the controllers differ from the locked matchup")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        result = run_pair(directory, path, lock)
        if result != read(directory / "match.json"):
            raise ValueError("outcomes differ from the published matchup")
        for name in ("rnn", "temper"):
            filename = name + ".csv.gz"
            with gzip.open(path / filename) as actual, gzip.open(directory / filename) as expected:
                while chunk := actual.read(1 << 20):
                    if chunk != expected.read(len(chunk)):
                        raise ValueError(f"{name} trajectory mismatch")
                if expected.read(1):
                    raise ValueError(f"{name} trajectory ended early")
    return result
