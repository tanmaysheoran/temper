"""Independently check the saved cases and optionally replay any complete case."""
import argparse
import gzip
import json
import tempfile
from pathlib import Path
import numpy as np

from .experiment import LEVELS, OUT, PACK, UNPACK, category, digest, room_for, run_case, outcome, write_json


def read_case(path):
    with gzip.open(path / "results.json.gz", "rt") as f:
        return json.load(f)


def verify(path):
    d = read_case(path)
    snaps = UNPACK(gzip.decompress((path / "checkpoints.pkl.gz").read_bytes()))
    agent, room = UNPACK(snaps["pre"])
    assert agent.steps == 0 and json.loads(json.dumps(room.config)) == d["config"] and room.tick_count == 0
    assert room.temp == 44 and not room.devices.any() and np.array_equal(room.mapping, d["config"]["mapping"])
    actions = [row[0] for row in d["trace"]]
    assert d["presses"] == [i+1 for i,a in enumerate(actions) if a == d["ac"]]
    assert d["strict"] == (d["discovered"] and len(d["presses"]) == 1)
    assert not any(row[2] for row in d["trace"][:-1])
    bs = d["branches"]
    if d["discovered"]:
        a, r = UNPACK(snaps["post"])
        assert len(bs) == 9 and a.steps == r.tick_count == len(actions)
        assert r.temp == d["trace"][-1][1] and d["trace"][-1][2]
        contexts = {room.config["context_id"]}
        for k, other in enumerate(d["other_rooms"],1):
            cfg = other["config"]
            assert cfg == json.loads(json.dumps(room_for(d["panel"],k).config)) and cfg["context_id"] not in contexts
            contexts.add(cfg["context_id"])
        for k in LEVELS:
            elapsed = sum(len(o["trace"]) for o in d["other_rooms"][:k])
            assert bs[f"wait{k}"]["elapsed"] == bs[f"other{k}"]["elapsed"] == elapsed
    else:
        assert snaps["post"] is None and len(actions) == 64 and set(bs) == {"zero"}
    for b in bs.values():
        acts, temps = b["actions"], np.array(b["temperature"])
        assert len(acts) == len(temps) == 96 and b["first"] == acts[0]
        assert b["room_digest"] == d["original_digest"] and b["category"] == category(acts[0],d["ac"])
        i = next((i for i,a in enumerate(acts) if a),None)
        assert (b["press"],b["latency"]) == ((acts[i],i+1) if i is not None else (None,None))
        inside = (temps >= 23) & (temps <= 25)
        hits = np.flatnonzero(inside[:64])
        entry = int(hits[0])+1 if hits.size else None
        assert b["band"] == inside.mean() and b["entry"] == entry
        assert b["thermal"] == int(entry is not None and inside[entry:entry+32].mean() >= .90)
    return dict(case=path.name,results_sha256=digest((path/"results.json.gz").read_bytes()),
                checkpoints_sha256=digest((path/"checkpoints.pkl.gz").read_bytes()))


def verify_smoke():
    rows = []
    for path in sorted((OUT/"smoke"/"cases").glob("*/")):
        integrity = verify(path)
        d = read_case(path)
        if d["discovered"]:
            snaps = UNPACK(gzip.decompress((path/"checkpoints.pkl.gz").read_bytes()))
            learned, _ = UNPACK(snaps["post"])
            original = room_for(d["panel"],0)
            memory_at_exit = learned.memory.state()
            behavior, probe = UNPACK(PACK(learned)), UNPACK(PACK(learned))
            # Reproduce the room entry and the side probe, then inspect every
            # associative array, counter and memory RNG before choose().
            expected_action = d["branches"]["immediate"]["first"]
            probe.predict(original.obs,d["ac"])
            memory_at_entry = behavior.memory.state()
            assert all(np.array_equal(v,memory_at_entry[k]) for k,v in memory_at_exit.items())
            assert int(behavior.choose(original.obs)) == expected_action
            trace = outcome(learned,PACK(original),d["panel"])
            assert trace == d["branches"]["immediate"]
        rows.append(integrity)
    write_json(OUT/"smoke"/"verified.json",rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",metavar="CASE")
    args = parser.parse_args()
    if args.replay:
        path = OUT/"cases"/args.replay
        d = read_case(path)
        manifest = json.loads((OUT/"manifest.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            run_case((d["panel"],d["genome"],manifest["genomes"][d["genome"]]["genome"],Path(tmp),True))
            assert read_case(Path(tmp)/"cases"/path.name) == d
        print("Reconstructed all saved traces and scores for",path.name)
    else:
        from concurrent.futures import ProcessPoolExecutor
        verify_smoke()
        paths = sorted(p.parent for p in (OUT/"cases").glob("*/results.json.gz"))
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(verify,paths))
        write_json(OUT/"verified.json",rows)
        print("Verified",len(rows),"cases")

if __name__ == "__main__":
    main()
