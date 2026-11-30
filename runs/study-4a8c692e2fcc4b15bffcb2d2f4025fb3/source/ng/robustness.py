"""Paired intervention and sensor-confounding assays on development permutations.

Each fresh agent receives one physical demonstration of each button. After a
room reset, three counterfactual copies choose once from the same hot state.
All three share trained q, spike circuit, parity, recent history, RNG state and
fixed sensory cue encoder. Interventions touch only learned association weights
(or explicit values in the lookup reference). The trained network stays fixed
throughout testing. The readout is scored against the evaluator's mapping.

Usage: python -m ng.robustness --output runs --seeds 24
"""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

from .baselines import make_agent
from .model import DEFAULT_GENOME, Room


CONDITIONS = {
    "controlled": {},
    "warm_ambient": {"ambient": 36., "leak": .1},
    "thermometer_noise": {"noise": .45},
    "weak_drifting_noisy": {"cooling": .4, "heating": .4,
                            "ambient": 32., "leak": .06, "noise": .45},
    "delayed_wait": {"delay": 3},
    "delayed_interleaved": {"delay": 3},
}
ARMS = ("intact", "erased", "shuffled")


def intervene(agent, arm, seed):
    """Replace only content-bearing synapses or lookup values, in place."""
    if arm not in ARMS:
        raise ValueError(f"unknown intervention {arm}")
    if arm == "intact":
        return
    memory = agent.memory
    rng = np.random.default_rng(seed)
    if hasattr(memory, "table"):
        keys = sorted(memory.table)
        if arm == "erased":
            # Clearing confidence as well as values matches zeroing the sixth neural output.
            memory.table.clear()
        else:
            values = [memory.table[k].copy() for k in keys]
            for dest, src in zip(keys, rng.permutation(len(keys))):
                memory.table[dest] = values[src]
    else:
        permutation = rng.permutation(memory.capacity)
        for weights in (memory.fast_weights, memory.slow_weights):
            if arm == "erased":
                weights.fill(0.)
            else:
                weights[:] = weights[permutation]


def _json(v):
    return json.dumps(v, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


def measure(room, agent, mapping, tie_order, log):
    """Four probes and one real action; there is no feedback during scoring."""
    predictions = []
    evidence = []
    decoded = []
    for button in range(1, 5):
        out, confidence = agent.predict(room.obs.copy(), button)
        t, light, sound = out[:3]
        scores = np.array([-t, t, light, sound])
        ties = np.isclose(scores, scores.max(), atol=1e-8)
        selected = next(int(s) for s in tie_order[button-1] if ties[s])
        qualified = bool(confidence > 0 and scores.max() > 1e-8 and ties.sum() == 1)
        decoded.append(selected)
        evidence.append(qualified and selected == mapping[button-1])
        predictions.append([*out, confidence])
    before = room.obs.copy()
    chosen = agent.choose(before.copy())
    after, reward = room.step(chosen)
    log("test", chosen, before, after, reward, room, agent)
    return dict(chosen=chosen, correct=int(chosen == int(np.argmin(mapping))+1),
                recall=float(np.mean(np.asarray(decoded) == mapping)), qualified=float(np.mean(evidence)),
                predictions=predictions, decoded=decoded,
                policy_event=agent.last_event, temp_change=float(after[0]-before[0]))


def _trial(db, directory, seed, model, case, mapping, genome=None):
    # Common random streams pair model types and all robustness conditions.
    g = DEFAULT_GENOME if genome is None else genome
    rng = np.random.default_rng(np.random.SeedSequence([3710091, seed]))
    agent_seed = int(rng.integers(2**31))
    test_seed = int(rng.integers(2**31))
    intervention_seed = int(rng.integers(2**31))
    tie_order = np.array([rng.permutation(4) for _ in range(4)])
    order = rng.permutation(np.arange(1, 5))
    trial = f"s{seed:04d}-{case}-{model}"
    artifacts = directory/"trials"/trial
    artifacts.mkdir(parents=True)
    trained = make_agent(model, g, agent_seed)
    np.savez_compressed(artifacts/"initial.npz", **trained.state())
    db.execute("INSERT INTO trial VALUES(?,?,?,?,?,?,?,?,?)", (
        trial, seed, model, case, _json(mapping), agent_seed, test_seed, intervention_seed, _json(order)))
    phase = "teaching"
    room_seed = 0
    tick = 0
    reset = 0

    def log(event, action, obs, after, reward, room, agent):
        nonlocal tick
        db.execute("INSERT INTO transition VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            trial, phase, reset, tick, event, room_seed, action, _json(obs), _json(after),
            reward, room.temp, (room.temp-24)**2, room.energy, _json(room.devices), room.velocity,
            _json(room.queue), _json(agent.last_event), _json(agent.circuit.stats), _json(agent.memory.stats)))
        tick += 1

    for i, button in enumerate(order):
        reset, tick = i, 0
        room_seed = int(rng.integers(2**31))
        room = Room(room_seed, dict({"initial":24., "ambient":24., "mapping":mapping},
                                    **CONDITIONS[case]))
        trained.reset_episode()
        log("reset", -1, room.obs, room.obs, 0., room, trained)
        sequence = [button] + [0]*int(room.config["delay"])
        if case == "delayed_interleaved":
            # A real nonthermal button displaces the original motor trace while the
            # first action is in flight. The distractor's physical effect is later.
            choices = [a for a in range(1,5) if a != button and mapping[a-1] in (2,3)]
            sequence[1] = int(rng.choice(choices))
        for j, a in enumerate(sequence):
            before = room.obs.copy()
            after, reward = room.step(int(a))
            trained.observe(before.copy(), int(a), after.copy(), float(reward))
            event = "target" if j == 0 else "distractor" if a else "wait"
            log(event, int(a), before, after, reward, room, trained)
    trained.reset_episode()
    fork_state = trained.state()
    np.savez_compressed(artifacts/"fork.npz", **fork_state)
    for arm in ARMS:
        agent = make_agent(model, g, agent_seed)
        agent.restore(fork_state)
        intervene(agent, arm, intervention_seed)
        phase = arm
        room_seed, reset, tick = test_seed, len(order), 0
        room = Room(room_seed, {"initial":44., "ambient":44., "mapping":mapping})
        log("reset", -1, room.obs, room.obs, 0., room, agent)
        np.savez_compressed(artifacts/(arm+"-initial.npz"), **agent.state())
        measured = measure(room, agent, mapping, tie_order, log)
        np.savez_compressed(artifacts/(arm+"-final.npz"), **agent.state())
        db.execute("INSERT INTO result VALUES(?,?,?,?,?,?,?,?,?,?)", (
            trial, arm, measured["chosen"], measured["correct"], measured["recall"],
            measured["qualified"], _json(measured["predictions"]), _json(measured["decoded"]),
            _json(measured["policy_event"]), measured["temp_change"]))


def run_study(output, seeds=24, genome=None):
    from .store import split_mapping

    g = DEFAULT_GENOME if genome is None else dict(genome)
    if not 1 <= seeds <= 10000:
        raise ValueError("seeds must be 1 to 10000")
    run = Path(output)/("robustness-"+uuid.uuid4().hex)
    run.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    # Eight complete network snapshots per trial; reserve a wide margin for
    # string metadata, NPZ headers and SQLite transition rows.
    worst = 0
    for model in ("fast_slow", "lookup"):
        raw = sum(np.asarray(x).nbytes for x in make_agent(model, g, 0).state().values())
        worst += 8*(2*raw+65536)+262144
    estimate = worst*seeds*len(CONDITIONS)
    free = shutil.disk_usage(run).free
    print(f"Preflight: {estimate/2**20:.1f} MiB budgeted; {free/2**20:.0f} MiB free.", flush=True)
    if estimate > free:
        raise OSError("Insufficient disk space for the configured robustness study")
    with sqlite3.connect(run/"records.sqlite") as db:
        db.executescript("""
        CREATE TABLE trial(id TEXT PRIMARY KEY, seed INTEGER, model TEXT, condition TEXT, mapping TEXT,
                           agent_seed INTEGER, test_seed INTEGER, intervention_seed INTEGER, teaching_order TEXT);
        CREATE TABLE transition(trial_id TEXT, phase TEXT, reset INTEGER, tick INTEGER, event TEXT,
           room_seed INTEGER, action INTEGER, observation TEXT, next_observation TEXT, reward REAL,
           temperature REAL, discomfort REAL, energy REAL, devices TEXT, velocity REAL, queue TEXT,
           memory_event TEXT, circuit_stats TEXT, memory_stats TEXT, PRIMARY KEY(trial_id,phase,reset,tick));
        CREATE TABLE result(trial_id TEXT, arm TEXT, chosen INTEGER, correct INTEGER, recall REAL,
           qualified REAL, predictions TEXT, decoded TEXT, policy_event TEXT, temp_change REAL,
           PRIMARY KEY(trial_id,arm));
        """)
        metadata = dict(run_id=run.name, seeds=seeds, split="development", protocol=1,
                        genome=g, conditions=CONDITIONS, python=platform.python_version(),
                        numpy=np.__version__, estimated_bytes=estimate, disk_free_before=free, source_hashes={
                            n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                            for n in ("robustness.py","model.py","neural.py","baselines.py","store.py")})
        (run/"configuration.json").write_text(json.dumps(metadata, indent=2))
        for seed in range(seeds):
            mapping = np.asarray(split_mapping("development", seed, master=False))
            for case in CONDITIONS:
                for model in ("fast_slow", "lookup"):
                    _trial(db, run, seed, model, case, mapping, genome=g)
            db.commit()
        query = """SELECT condition,model,arm,count(*) AS trials,SUM(correct) AS selected_ac,
          AVG(correct) AS ac_rate,AVG(recall) AS recall,AVG(qualified) AS evidenced_recall
          FROM result JOIN trial ON trial.id=result.trial_id GROUP BY condition,model,arm
          ORDER BY condition,model,arm"""
        result = db.execute(query)
        with (run/"summary.csv").open("w",newline="") as dest:
            writer = csv.writer(dest)
            writer.writerow([c[0] for c in result.description])
            writer.writerows(result)
    metadata["elapsed_seconds"] = time.perf_counter()-start
    (run/"configuration.json").write_text(json.dumps(metadata,indent=2))
    print(run)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs")
    parser.add_argument("--seeds", type=int, default=24)
    args = parser.parse_args()
    run_study(args.output,args.seeds)
