"""Return to the Original Room. Run from the NeuroGenesis project root."""
import argparse
import gzip
import hashlib
import io
import json
import os
import pickle
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ng.v2.config import DEFAULT_GENOME_V2
from ng.v2.envs import (ProceduralRoom, _decode_effect_calibrated, derive_seed,
                        procedural_room_config, run_thermal_episode)
from ng.v2.organism import NeuralOrganismV2
from .locked import OUT, V2

BUDGET = 64
LEVELS = (1, 5, 20)
PACK = lambda obj: pickle.dumps(obj, protocol=5)
UNPACK = pickle.loads


def seed(*parts):
    return derive_seed("test_locked", "V3-return-01", *parts)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic(path, raw):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def write_json(path, obj):
    atomic(path, json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def room_for(panel, k):
    idx = seed("config", panel, k)
    cfg = procedural_room_config("test_locked", 1, idx)
    cfg.update(context_id=1 + 21 * panel + k)
    return ProceduralRoom(seed("room", panel, k), cfg)


def tick(agent, room):
    before = room.obs
    assert set(before) == {"state", "context", "action_features"} and before["action_features"] is None
    action = int(agent.choose(before))
    after, reward = room.step(action)
    agent.observe(before, action, after, reward)
    return action


def explore(agent, room, other=False, budget=BUDGET):
    ac = room.mapping.tolist().index(0) + 1
    trace = []
    presses = []
    for t in range(1, budget + 1):
        temp = room.temp
        action = tick(agent, room)
        if action == ac:
            presses.append(t)
        # Removing just the current AC force raises next T by this much
        # at fixed pre-step state, action, noise and other device settings.
        ac_contribution = (1-room.config["inertia"])*room.config["cooling"]*int(room.devices[0])
        cool = bool(presses and temp > room.temp and ac_contribution >= 0.08)
        bound = bool(action and action in agent.last_event["formation"])
        trace.append([action, room.temp, cool, bound])
        if (other and bound) or (not other and cool):
            return trace, True, presses
    return trace, False, presses


def category(action, ac):
    if action is None:
        return "timeout"
    if action == 0:
        return "noop"
    return "correct" if action == ac else "wrong"


def outcome(agent, original, panel):
    # Independent whole-object round trips include all child RNGs. No organism
    # method is invoked on room entry. Test and probe use independent agents.
    state = PACK(agent)
    behavior = UNPACK(state)
    probe = UNPACK(state)
    room = UNPACK(original)
    ac = room.mapping.tolist().index(0) + 1
    pred, fam = probe.predict(UNPACK(original).obs, ac)
    tie = np.random.default_rng(seed("tie", panel)).permutation(4)
    decoded, qualified = _decode_effect_calibrated(pred, fam, 4, tie)
    metrics, path = run_thermal_episode(behavior, room)
    actions = path["action"].tolist()
    pressed = next((i for i, a in enumerate(actions) if a), None)
    first = actions[0] if actions else None
    return dict(first=first, category=category(first, ac), press=actions[pressed] if pressed is not None else None,
                latency=pressed+1 if pressed is not None else None, recall=int(qualified and decoded == 0),
                decoded=decoded, qualified=qualified, familiarity=float(fam), prediction=pred.tolist(),
                thermal=metrics["success"], band=metrics["time_in_range"]/metrics["interactions"],
                maintenance=metrics["maintenance"], entry=metrics["time_to_target"],
                actions=actions, temperature=path["temperature"].tolist(),
                room_digest=digest(original))


def neutral_tick(agent, obs):
    # No operative buttons in the waiting chamber. The motor circuit runs,
    # but the only executed action is no-op. Ordinary plasticity stays active.
    agent.choose(obs)
    agent.observe(obs, 0, obs, 0.0)


def run_case(job):
    panel, gid, genome, root, smoke = job
    dst = root / "cases" / f"{panel:04}_{gid}"
    dst.mkdir(parents=True, exist_ok=True)
    room = room_for(panel, 0)
    original = PACK(room)
    agent = NeuralOrganismV2(genome, seed("agent", panel))
    pre = PACK((agent, room))
    trace, found, presses = explore(agent, room)
    data = dict(panel=panel, genome=gid, config=room.config, agent_seed=agent.seed,
                original_digest=digest(original), ac=room.mapping.tolist().index(0)+1,
                trace=trace, presses=presses, discovered=found, strict=found and len(presses)==1,
                delay_ticks=len(trace)-presses[0] if found else None, branches={}, other_rooms=[])
    # Keep full snapshots for every start and every learning event.
    snapshots = {"pre": pre, "post": PACK((agent, room)) if found else None}
    atomic(dst/"checkpoints.pkl.gz", gzip.compress(PACK(snapshots), compresslevel=1, mtime=0))
    zero, _ = UNPACK(pre)
    branches = data["branches"]
    branches["zero"] = outcome(zero, original, panel)
    if found:
        branches["immediate"] = outcome(agent, original, panel)
        if smoke:
            saved = UNPACK(gzip.decompress((dst/"checkpoints.pkl.gz").read_bytes()))
            restored, restored_room = UNPACK(saved["post"])
            assert restored_room.temp == room.temp and restored.steps == agent.steps
            assert branches["immediate"] == outcome(restored, original, panel)
            restored, restored_room = UNPACK(saved["pre"])
            assert explore(restored, restored_room) == (trace, found, presses)
        erased = UNPACK(snapshots["post"])[0]
        erased.memory.erase_fast()
        branches["erased"] = outcome(erased, original, panel)
        waiting = UNPACK(snapshots["post"])[0]
        neutral = ProceduralRoom(0, {"initial":24., "ambient":24.}).obs
        completed = 0
        for k in range(1, 21):
            other = room_for(panel, k)
            tr, formed, _ = explore(agent, other, other=True)
            completed += int(formed)
            for _ in tr:
                neutral_tick(waiting, neutral)
            assert waiting.steps == agent.steps
            data["other_rooms"].append(dict(config=other.config, trace=tr, formed=formed))
            if k in LEVELS:
                for kind, obj in (("other", agent), ("wait", waiting)):
                    branches[f"{kind}{k}"] = outcome(obj, original, panel)
                    branches[f"{kind}{k}"].update(elapsed=agent.steps-len(trace), learned_rooms=completed if kind=="other" else 0)
    assert all(b["room_digest"] == data["original_digest"] for b in branches.values())
    atomic(dst/"results.json.gz", gzip.compress(json.dumps(data, allow_nan=False).encode(), compresslevel=1, mtime=0))
    return gid, found, data["strict"]


def manifest():
    archive = json.loads((V2/"evolution_summary.json").read_text())
    cfg = json.loads((V2/"config.json").read_text())
    genomes = {}
    for c in archive["seed_champions"]:
        path = V2/c["state_path"]
        genomes[c["id"]] = dict(genome=c["genome"], evolution_seed=cfg["seed"]+10007*c["seed_run"],
                                source=str(V2/"evolution_summary.json"), checkpoint=str(path),
                                checkpoint_sha256=digest(path.read_bytes()))
    genomes["unevolved"] = dict(genome=DEFAULT_GENOME_V2, source="ng/v2/config.py#DEFAULT_GENOME_V2")
    sources = sorted(Path("ng/v2").glob("*.py")) + [Path("ng/v3/experiment.py"), Path("ng/v3/locked.py")]
    return dict(run_id=OUT.name, genomes=genomes, champion=archive["overall_champion"]["id"],
                v2_config=cfg, v2_manifest=str(V2/"manifest.jsonl"), v2_archive_hash=digest((V2/"evolution_summary.json").read_bytes()),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                sources={str(p):digest(p.read_bytes()) for p in sources}, python=platform.python_version(),
                numpy=np.__version__, room_budget=BUDGET, interference=list(LEVELS), target=100,
                wall_hours=8, report_reserve_minutes=15, seed_namespace="test_locked/V3-return-01",
                seed_code="ng/v3/experiment.py:seed,room_for,run_case")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    root = OUT/"smoke" if args.smoke else OUT
    root.mkdir(exist_ok=True)
    m = manifest()
    path = root/"manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == m, "frozen manifest changed"
    else:
        write_json(path,m)
    if args.smoke:
        assert [category(a,2) for a in [0,None,1,2]] == ["noop","timeout","wrong","correct"]
        # Motor-silenced smoke fixture exercises budget expiry without feeding actions.
        r = room_for(1000,0)
        a = NeuralOrganismV2(DEFAULT_GENOME_V2,0,interventions={"disable_spiking":True})
        tr, found, presses = explore(a,r,budget=3)
        assert not found and not presses and [e[0] for e in tr]==[0]*3
        # Permuting effect labels must leave every initial sensory channel identical.
        alternate = ProceduralRoom(0,{**r.config,"mapping":r.mapping[::-1].tolist()})
        pristine = room_for(1000,0)
        assert all(np.array_equal(v,alternate.obs[k]) for k,v in pristine.obs.items())
    deadline = time.monotonic()+ (8*60-15)*60
    with ProcessPoolExecutor(args.workers) as pool:
        for i in range(1 if args.smoke else m["target"]):
            panel = 1000+i if args.smoke else i
            jobs = [(panel,gid,g["genome"],root,args.smoke) for gid,g in m["genomes"].items()
                    if not (root/"cases"/f"{panel:04}_{gid}"/"results.json.gz").exists()]
            if time.monotonic() >= deadline:
                break
            results = list(pool.map(run_case,jobs))
            if args.smoke and results:
                assert any(r[1] for r in results)
            write_json(root/"progress.json",dict(last_complete_panel=panel,genomes=len(m["genomes"])))
            if results:
                print(panel,results,flush=True)


if __name__ == "__main__":
    main()
