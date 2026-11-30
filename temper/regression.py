"""Independent ridge-regression controller for the v3 room experiment."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .v3.room import Room, cases, seed_for
from .v3.trials import metrics, totals


def features(room, previous):
    senses = room.observe()
    values = (True, len(room.mapping) == 5, room.impairment > 0, *senses, *previous)
    return [i for i, active in enumerate(values) if active]


def solve(matrix, target):
    """Gaussian elimination on the positive-definite ridge normal equations."""
    rows = [row[:] + [y] for row, y in zip(matrix, target)]
    size = len(rows)
    for i in range(size):
        pivot = rows[i]
        for row in rows[i + 1:]:
            scale = row[i] / pivot[i]
            for j in range(i + 1, size + 1):
                row[j] -= scale * pivot[j]
    weights = [0.] * size
    for i in reversed(range(size)):
        weights[i] = (rows[i][-1] - sum(rows[i][j] * weights[j]
                      for j in range(i + 1, size))) / rows[i][i]
    return weights


def episode(config, case, weights=None):
    room = Room(config["room"], case, config["ticks"])
    rng = random.Random(seed_for(case.seed, "regression exploration"))
    previous = (False,) * len(room.observe())
    trajectory = []
    comfort = excursion = presses = 0
    low, high = config["room"]["comfort"]
    while not room.done:
        active = features(room, previous)
        previous = room.observe()
        actions = range(len(room.mapping) + 1)  # zero means wait
        if weights is None:
            action = rng.choice(actions)
        else:
            action = max(actions, key=lambda a: sum(weights[a][i] for i in active))
        room.step(action - 1 if action else None)
        comfortable = low <= room.temp <= high
        comfort += comfortable
        excursion += max(low - room.temp, room.temp - high, 0)
        presses += bool(action)
        trajectory.append((active, action, 1 + comfortable - 10 * bool(room.death)))
    row = dict(stage=case.stage, mode=case.mode, seed=case.seed, survived=int(not room.death),
               ticks=room.tick, comfort=comfort/config["ticks"], excursion=excursion/room.tick,
               energy=room.energy, presses=presses, death=room.death)
    return trajectory, row


def fit(config, batches):
    size = 3 + 2 * len(Room(config["room"], cases(config["seed"], "selection", 0, [1], 1)[0],
                            config["ticks"]).observe())
    grams = [[[float(i == j) for i in range(size)] for j in range(size)] for _ in range(6)]
    targets = [[0.] * size for _ in grams]
    for batch in range(batches):
        for case in cases(config["seed"], "selection", batch, (1, 2, 3), 1):
            trajectory, _ = episode(config, case)
            value = 0.
            for active, action, reward in reversed(trajectory):
                value = reward + 0.9 * value
                for i in active:
                    targets[action][i] += value
                    row = grams[action][i]
                    for j in active:
                        row[j] += 1
    return [solve(gram, target) for gram, target in zip(grams, targets)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, help="evaluate previously fitted weights")
    parser.add_argument("--training-batches", type=int, default=128)
    parser.add_argument("--locked-batches", type=int, default=64)
    args = parser.parse_args()
    if min(args.training_batches, args.locked_batches) < 1:
        parser.error("batch counts must be positive")
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    model = json.loads(args.model.read_text()) if args.model else dict(
        weights=fit(config, args.training_batches), training_batches=args.training_batches,
        config=config, method="ridge regression of discounted returns, one model per action")
    if model["config"] != config:
        parser.error("model and evaluation configurations differ")
    (args.output / "model.json").write_text(json.dumps(model))
    groups = defaultdict(list)
    with (args.output / "cases.jsonl").open("w") as stream:
        for batch in range(args.locked_batches):
            for case in cases(config["seed"], "locked", batch, (1, 2, 3), 1):
                _, row = episode(config, case, model["weights"])
                stream.write(json.dumps(dict(batch=batch, **row)) + "\n")
                groups["all"].append(row)
                groups[f"{case.stage}/{case.mode}"].append(row)
    summary = {}
    for key, rows in groups.items():
        score = metrics(totals(dict(row, transfer=False, neural_cost=0, resources={},
                                    post_exchange_edits={}) for row in rows))
        summary[key] = {k: score[k] for k in ("trials", "survival", "comfort", "excursion",
                                               "mean_ticks", "energy")}
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
