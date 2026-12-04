"""Export Temper v3 brain maps for lackofabetter.work, one evolved controller per file.

A brain map holds a controller's inherited circuit (every neuron and connection it is born with) and the
spikes from one recorded lifetime in a v3 room, in the format read by experiments/temper/brain-map.js.

Pick controllers by generation (that generation's elite) or by ID:

  python3 scripts/export_v3_brain_maps.py OUT_DIR --arm fixed --generation 8775 --generation 4000
  python3 scripts/export_v3_brain_maps.py OUT_DIR --arm plastic --id g003498-004
  python3 scripts/export_v3_brain_maps.py OUT_DIR --preset        # the set published on the site + index.json

Files are written to OUT_DIR/<arm>-g<generation>.json (elites) or OUT_DIR/<arm>-<id>.json (others).
The replay room is the generation's own training stage (locked batch 0, panel remapped at tick 48); stage 4
controllers replay their shared endurance room. Needs the explorer caches (python3 explorer/build.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "explorer"))

from temper.v3.brain import INPUTS, OUTPUTS  # noqa: E402
from temper.v3.room import SENSES, Case, cases  # noqa: E402
from sim import CACHE, RUNS, arm_setup, simulate  # noqa: E402
from server import checkpoint, edge_effects, recover  # noqa: E402

ARMS = {"fixed": "Fixed wiring", "plastic": "Live rewiring"}
RUN_NAMES = {"fixed": "v3-fixed-wiring-eight-hour", "plastic": "v3-eight-hour"}
REGIONS = [  # key, label, genome type, note
    ("sensory", "Senses", "sensory_relay", "Boolean sensory ports: temperature band, trend, distress, relief, devices, last click"),
    ("assoc", "Association", "excitatory_association", "Excitatory neurons; their input synapses carry a trace and a weight"),
    ("gate", "Neuromodulatory", "neuromodulatory_neuron", "Send a consolidation gate to association neurons"),
    ("inhib", "Inhibitory", "inhibitory_interneuron", "Suppress firing in association and button neurons"),
    ("disinhib", "Disinhibitory", "disinhibitory_interneuron", "Inhibit the inhibitory neurons"),
    ("motor", "Buttons", "output_projection", "A spike is a vote for that physical button"),
]
KIND = {"sensory": "ports", "motor": "ports"}
TYPE_LABEL = {"sensory_relay": "Sensory port", "excitatory_association": "Association neuron",
              "neuromodulatory_neuron": "Neuromodulatory neuron", "inhibitory_interneuron": "Inhibitory interneuron",
              "disinhibitory_interneuron": "Disinhibitory interneuron", "output_projection": "Button output"}
WEIGHT = {"excitation": 1.0, "inhibition": -1.0, "consolidation": 0.4}


def generations():
    return json.loads((CACHE / "generations.json").read_text())


def elite_id(arm, gen):
    g = generations()[arm]
    i = gen - g["gen"][0]
    if not 0 <= i < len(g["gen"]):
        raise SystemExit(f"{arm} has generations {g['gen'][0]}–{g['gen'][-1]}")
    return f"g{gen:06d}-{g['elite'][i]:03d}", g["stage"][i], i


def replay_case(arm, stage):
    config, _, _ = arm_setup(arm)
    if stage == 4:
        return Case(4, "remap", checkpoint("fixed")["endurance_best"]["seed"])
    return next(c for c in cases(config["seed"], "locked", 0, (stage,), 1) if c.mode == "remap")


def export(arm, ident, *, stage=None, kind="elite", label=None):
    gen = int(ident[1:7])
    if stage is None:
        g = generations()[arm]
        i = gen - g["gen"][0]
        stage = g["stage"][i] if 0 <= i < len(g["gen"]) else 4
    profile, source = recover(arm, ident)
    config, genome, raw = arm_setup(arm)
    case = replay_case(arm, stage)
    cap = 160 if stage == 4 else None
    result = simulate(genome, config, case, profile, "intact", max_ticks=cap)
    kinds, edges = edge_effects(raw, profile["genes"])
    col = {c: i for i, c in enumerate(result["columns"])}

    # Units: inherited neurons plus any grown during this lifetime, grouped by region.
    grown = [n for n in result["neurons"] if n not in kinds]
    for n in grown:
        kinds[n] = "excitatory_association"
    order = {r[2]: k for k, r in enumerate(REGIONS)}
    names = sorted(kinds, key=lambda n: (order[kinds[n]], 0 if n in INPUTS or n in OUTPUTS else 1,
                                         int(n[2:]) if n in INPUTS else int(n[3:]) if n in OUTPUTS else 0,
                                         (n.startswith("new"), int("".join(ch for ch in n if ch.isdigit()) or 0))))
    index = {n: i for i, n in enumerate(names)}
    present = [r for r in REGIONS if any(kinds[n] == r[2] for n in names)]
    rkey = {r[2]: k for k, r in enumerate(present)}
    region_of = [rkey[kinds[n]] for n in names]

    def display(n):
        if n in INPUTS:
            return SENSES[INPUTS.index(n)]
        if n in OUTPUTS:
            return f"button {OUTPUTS.index(n)}"
        return n + (" (grown this life)" if n in grown else "")

    edge_rows, seen = [], set()
    for s, t, effect, memory in edges:
        w = 0.5 if memory else WEIGHT.get(effect, 1.0)
        edge_rows.append([index[s], index[t], w])
        seen.add((s, t))
    for r in result["rows"]:  # edges grown during life
        for kind_, ends in r[col["edits"]]:
            pairs = [(ends[0], ends[1])] if kind_ == "grow_edge" else (
                [(ends[0], ends[1]), (ends[1], ends[2])] if kind_ == "grow_neuron" else [])
            for s, t in pairs:
                if (s, t) not in seen and s in index and t in index:
                    edge_rows.append([index[s], index[t], 0.5])
                    seen.add((s, t))
    links = Counter((present[region_of[a]][0], present[region_of[b]][0]) for a, b, _ in edge_rows)

    # One frame per tick: every unit that fired in either of the tick's two neural updates.
    frames = [sorted(index[result["neurons"][s]] for s in r[col["spikes"]] if result["neurons"][s] in index)
              for r in result["rows"]]
    mapping = result["mappings"]

    def press(tick, button):
        if button < 0:
            return "waited"
        m = mapping[0]["mapping"]
        for e in mapping:
            if e["tick"] < tick:
                m = e["mapping"]
        return f"pressed button {button} ({m[button]})"

    edits = Counter(kind_ for r in result["rows"] for kind_, _ in r[col["edits"]])
    g = generations()[arm]
    i = gen - g["gen"][0]
    score = None
    if 0 <= i < len(g["gen"]) and g["gen"][i] == gen and kind == "elite":
        score = {"survival": g["e_survival"][i], "comfort": g["e_comfort"][i], "ticks_alive": g["e_alive"][i]}
    senses_wired = sorted({SENSES[INPUTS.index(s)] for s, _, _, _ in edges if s in INPUTS}, key=SENSES.index)
    room = result["initial"]
    outcome = ("survived" if result["survived"] and result["ended"] else
               f"alive at tick {result['ticks']}" if not result["ended"] else
               f"died at tick {result['ticks']} ({result['death'].replace('_', ' ')})")
    title = label or f"{ARMS[arm]} · generation {gen:,} elite"
    stage_text = "stage 4 endurance room, first 160 ticks" if stage == 4 else f"one 96-tick stage {stage} room (locked batch 0, panel remapped at tick 48)"
    return {
        "id": "v3",
        "title": title,
        "source": f"{RUN_NAMES[arm]} · {ident} ({source}) · {stage_text}",
        "regions": [{"key": r[0], "label": r[1], "kind": KIND.get(r[0], "spiking"),
                     "n": sum(1 for n in names if kinds[n] == r[2]), "note": r[3]} for r in present],
        "region_of": region_of,
        "excitatory": [0 if kinds[n] in ("inhibitory_interneuron", "disinhibitory_interneuron") else 1 for n in names],
        "names": [display(n) for n in names],
        "types": [TYPE_LABEL[kinds[n]] for n in names],
        "edges": edge_rows,
        "links": [{"source": a, "target": b, "synapses": c} for (a, b), c in sorted(links.items())],
        "frames": frames,
        "tick_end": list(range(1, len(frames) + 1)),
        "ticks": {"action": [r[col["button"]] + 1 for r in result["rows"]],
                  "temperature": [round(r[col["temperature"]], 3) for r in result["rows"]],
                  "labels": [press(r[col["tick"]], r[col["button"]]) for r in result["rows"]]},
        "totals": {"units": len(names), "spiking": len(names), "synapses": len(edge_rows)},
        "v3": {
            "arm": arm, "generation": gen, "controller": ident, "kind": kind, "stage": stage,
            "threshold": round(profile["genes"]["threshold"], 3), "cooldown": profile["genes"]["cooldown"],
            "hidden": len(profile["genes"]["nodes"]), "edges": len(profile["genes"]["edges"]),
            "senses_wired": senses_wired, "train_score": score,
            "room": {"stage": case.stage, "mode": case.mode, "seed": str(case.seed), "delay": room["delay"],
                     "outdoors": "warm" if room["warm"] > 0 else "cold", "start": round(room["temperature"], 1),
                     "power_on": bool(room["devices"] & 8), "vent_open": bool(room["devices"] & 16),
                     "mapping": mapping},
            "outcome": outcome, "comfort": round(result["comfort"], 4), "presses": result["presses"],
            "edits": dict(edits),
        },
    }


def preset():
    """Generations published on the site: every 500, every stage change, and the notable controllers."""
    gens = generations()
    picks = []
    for arm in ("fixed", "plastic"):
        g = gens[arm]
        last = g["gen"][-1]
        chosen = set(range(0, last + 1, 500)) | {last, 25, 50, 100, 250}
        for k in range(1, len(g["stage"])):
            if g["stage"][k] != g["stage"][k - 1]:
                chosen |= {g["gen"][k - 1], g["gen"][k]}
        if arm == "fixed":
            chosen |= {8775}
        if arm == "plastic":
            chosen |= {8734}
        picks += [(arm, gen) for gen in sorted(chosen)]
    summary = json.loads((CACHE / "summary.json").read_text())
    special = [("fixed", summary["champion"]["id"], "champion", "Endurance champion", 4)]
    special += [("plastic", p["id"], "finalist", "Live-rewiring finalist", 3) for p in summary["runs"]["plastic"]["archive"]]
    special += [("fixed", "g003612-000", "finalist", "Best fixed-wiring finalist", 3)]
    return picks, special


def write(out, data, name):
    path = out / name
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def entry(data, file):
    v = data["v3"]
    return {"file": file, "arm": v["arm"], "generation": v["generation"], "controller": v["controller"],
            "kind": v["kind"], "stage": v["stage"], "title": data["title"], "train_score": v["train_score"],
            "outcome": v["outcome"], "threshold": v["threshold"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", choices=sorted(ARMS), default="fixed")
    ap.add_argument("--generation", type=int, action="append", default=[])
    ap.add_argument("--id", action="append", default=[], help="any evaluated controller, e.g. g008833-018")
    ap.add_argument("--preset", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    jobs = [(a.arm, gen, None, "elite", None) for gen in a.generation]
    jobs += [(a.arm, None, ident, "controller", None) for ident in a.id]
    specials = []
    if a.preset:
        picks, specials = preset()
        jobs += [(arm, gen, None, "elite", None) for arm, gen in picks]
    for arm, gen, ident, kind, label in jobs:
        if gen is not None:
            ident, stage, _ = elite_id(arm, gen)
            data = export(arm, ident, stage=stage, kind="elite")
            name = f"{arm}-g{gen:05d}.json"
        else:
            data = export(arm, ident, kind=kind, label=label)
            name = f"{arm}-{ident}.json"
        path = write(a.out, data, name)
        manifest.append(entry(data, name))
        print(f"{path}: {path.stat().st_size / 1024:.0f} KB · {data['totals']['units']} units · "
              f"{len(data['edges'])} edges · {data['v3']['outcome']}")
    for arm, ident, kind, label, stage in specials:
        data = export(arm, ident, stage=stage, kind=kind, label=f"{label} · {ident}")
        name = f"{arm}-{ident}.json"
        path = write(a.out, data, name)
        manifest.append(entry(data, name))
        print(f"{path}: {path.stat().st_size / 1024:.0f} KB · {data['v3']['outcome']}")
    if a.preset:
        index = {"arms": {arm: {"label": ARMS[arm], "elites": [m for m in manifest if m["arm"] == arm and m["kind"] == "elite"]}
                          for arm in ARMS},
                 "saved": [m for m in manifest if m["kind"] != "elite"]}
        write(a.out, index, "index.json")
        print(f"{a.out / 'index.json'}: {len(manifest)} brain maps")


if __name__ == "__main__":
    main()
