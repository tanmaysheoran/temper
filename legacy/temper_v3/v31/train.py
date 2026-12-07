"""Replay the fixed-wiring run's room schedule with an on-policy RNN."""
import fcntl
import hashlib
import json
import os
import platform
import time
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from temper.v3.evolution import atomic_json, connect
from temper.v3.room import Case, Room, cases, seed_for
from temper.v3.run import read
from . import model

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "runs/v3-fixed-wiring-eight-hour"
TRAIN_SEED = 31031
HISTORICAL_STAGES = ((1, 117), (2, 58), (3, 8602), (4, 57))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def writer(directory):
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another writer is using {directory}") from exc
        yield


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(tmp, path)


def schedule():
    """The database omits the last, paused generation. Its status supplies that slot."""
    status = read(ARCHIVE / "status.json")
    with closing(connect(ARCHIVE, readonly=True)) as db:
        rows = list(db.execute("SELECT generation, json_extract(summary, '$.stage') "
                               "FROM generations ORDER BY generation"))
    rows.append((status["generation"], status["stage"]))
    expected = [stage for stage, count in HISTORICAL_STAGES for _ in range(count)]
    if rows != list(enumerate(expected)):
        raise ValueError("the archive differs from the V3.1 training schedule")
    return expected


def training_cases(config, record, generation, stage):
    if stage == 4:
        return [Case(4, "remap", record["seed"])]
    return cases(config["seed"], "selection", generation, [stage], config["selection_repeats"])


def generation(weights, first, second, config, record, index, stage):
    suite = training_cases(config, record, index, stage)
    horizon = config["ticks"] if stage < 4 else None
    cap = horizon or record["ticks_alive"]
    rooms = [Room(config["room"], case, horizon) for case in suite for _ in range(config["population"])]
    n = len(rooms)
    buttons = len(rooms[0].mapping)
    rng = np.random.default_rng(seed_for(TRAIN_SEED, "rollouts", index))
    hidden = np.zeros((n, model.HIDDEN))
    wait = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    senses = np.zeros((n, model.INPUTS))
    injury = np.zeros(n)
    gradients = {name: np.zeros_like(w) for name, w in weights.items()}
    steps = []
    ticks = comfort_ticks = survivors = 0
    low, high = config["room"]["comfort"]
    for tick in range(1, cap + 1):
        live = np.flatnonzero(active)
        for i in live:
            room = rooms[i]
            senses[i] = room.observe()
            injury[i] = room.impairment
        hidden, wait, actions, cache = model.policy(weights, senses, hidden, injury, wait, buttons, rng)
        if len(steps) == model.WINDOW:
            model.backward(weights, steps, cache[-1], gradients)
            steps.clear()
        continues = active.copy()
        reward = np.zeros(n)
        ticks += len(live)
        for i in live:
            room = rooms[i]
            button = int(actions[i])
            room.step(button if button >= 0 else None)
            alive = room.death is None
            comfortable = low <= room.temp <= high
            comfort_ticks += int(comfortable)
            ended = not alive or tick == cap
            continues[i] = not ended
            survivors += int(ended and alive)
            raw_reward = int(alive)
            if stage < 4:
                raw_reward += int(comfortable) + cap * int(ended and alive)
            reward[i] = raw_reward / 16
        steps.append((cache, reward, active, continues))
        active = continues
        if not active.any():
            break
    model.backward(weights, steps, np.zeros(n), gradients)
    model.adam(weights, gradients, first, second, index + 1, ticks)
    return dict(rooms=n, ticks=ticks, comfort_ticks=comfort_ticks, survived_to_cap=survivors)


def protocol():
    paths = [Path(__file__), Path(model.__file__), ROOT / "temper/v3/room.py",
             ARCHIVE / "config.json", ARCHIVE / "endurance-champion.json", ARCHIVE / "genome.json"]
    return dict(seed=TRAIN_SEED, stages=HISTORICAL_STAGES, python=platform.python_version(),
                numpy=np.__version__, source={p.name: digest(p) for p in paths})


def train(directory, stop_after=None):
    stages = schedule()
    config = read(ARCHIVE / "config.json")
    record = read(ARCHIVE / "endurance-champion.json")["record"]
    settings = protocol()
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if stop_after is not None and not 1 <= stop_after <= len(stages):
        raise ValueError(f"--stop-after must be between 1 and {len(stages)}")
    with writer(directory):
        checkpoint = directory / "checkpoint.npz"
        weights = model.initialize(TRAIN_SEED)
        first = {name: np.zeros_like(w) for name, w in weights.items()}
        second = {name: np.zeros_like(w) for name, w in weights.items()}
        stats = [{} for _ in range(4)]
        start = 0
        elapsed = 0.
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                state = json.loads(str(saved["metadata"]))
                if signature != state["signature"]:
                    raise ValueError("checkpoint belongs to a different training protocol")
                start, stats, elapsed = state["completed"], state["stats"], state["seconds"]
                for group, prefix in ((weights, ""), (first, "m_"), (second, "v_")):
                    for name in group:
                        group[name] = saved[prefix + name]
        elif any(p.name != "writer.lock" for p in directory.iterdir()):
            raise ValueError("use an empty training directory or resume an existing checkpoint")
        if (directory / "training.json").exists():
            frozen = read(directory / "training.json")
            if start != len(stages) or frozen["policy_sha256"] != digest(directory / "policy.npz"):
                raise ValueError("completed training bundle failed its integrity check")
            return
        began = time.monotonic()
        end = stop_after or len(stages)
        for index in range(start, end):
            stage = stages[index]
            row = generation(weights, first, second, config, record, index, stage)
            totals = stats[stage - 1]
            for name, count in dict(row, generations=1).items():
                totals[name] = totals.get(name, 0) + count
            completed = index + 1
            if completed % 25 == 0 or completed == end or stage != stages[completed]:
                seconds = elapsed + time.monotonic() - began
                state = dict(signature=signature, completed=completed, stats=stats, seconds=seconds)
                save_arrays(checkpoint, **weights, **{"m_" + k: v for k, v in first.items()},
                            **{"v_" + k: v for k, v in second.items()}, metadata=json.dumps(state))
                print(f"{completed}/{len(stages)} generations, stage {stage}, {seconds:.1f}s", flush=True)
        if end == len(stages) and start <= end:
            if not all(np.isfinite(w).all() for w in weights.values()):
                raise ValueError("nonfinite final weights")
            policy_path = directory / "policy.npz"
            save_arrays(policy_path, **weights)
            atomic_json(directory / "training.json", dict(
                protocol=settings, completed=len(stages), stages=stats,
                seconds=elapsed + time.monotonic() - began, policy_sha256=digest(policy_path)))
