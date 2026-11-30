"""One shared, uncapped room for comparative endurance selection."""

import time

from .evolution import breed, pack, profile_only, save, save_branch_history
from .room import Case, seed_for
from .trials import lifetime_steps, metrics, totals


def endurance_step(path, db, state, config, genome, status):
    generation = state["generation"]
    case = Case(4, "remap", seed_for(config["seed"], "observation", 0, 3, "remap", 0))
    population = state["population"]
    active = {p["id"]: lifetime_steps(genome, config, case, p) for p in population}
    profiles = {p["id"]: p for p in population}
    results = {}
    started = time.monotonic()
    last_update = started
    tick = 0
    while active:
        if tick % 16 == 0 and (path / "STOP").exists():
            with db:
                save(db, state)
            return False
        tick += 1
        alive = []
        for name, trial in list(active.items()):
            try:
                room = next(trial)
            except StopIteration as end:
                results[name] = end.value
                del active[name]
            else:
                if not room.done:
                    alive.append(name)
        record = state.get("endurance_best") or {"ticks_alive": 0}
        if alive and tick > record["ticks_alive"]:
            name = alive[0]
            state["endurance_best"] = {"id": name, "generation": generation, "ticks_alive": tick,
                                       "seed": case.seed}
            state["endurance_champion"] = profile_only(profiles[name])
        milestone = tick == 100 and alive and 4 not in state["mastered"]
        if milestone:
            state["mastered"].append(4)
        if milestone or time.monotonic() - last_update >= 5:
            with db:
                save(db, state)
            status("running")
            last_update = time.monotonic()

    scored = []
    for profile in population:
        row = results[profile["id"]]
        score = metrics(totals([row]))
        score["ticks_alive"] = row["ticks_alive"]
        scored.append(dict(profile, score=score))
    order = endurance_order(scored)
    elite = order[0]
    if state["endurance_best"]["generation"] == generation:
        state["endurance_best"]["id"] = elite["id"]
        state["endurance_champion"] = profile_only(elite)
    summary = {"stage": 4, "elite": elite["id"], "score": elite["score"], "population": len(order),
               "seed": case.seed, "transfer_events": sum(r["transfer"] for r in results.values()),
               "seconds": time.monotonic() - started}
    state.update(generation=generation+1, population=breed(genome, config, generation, order, elite),
                 last_training_seconds=summary["seconds"])
    with db:
        db.execute("INSERT INTO generations VALUES(?,?)", (generation, pack(summary)))
        for p in scored:
            row = results[p["id"]]
            entry = dict(parent=p["parent"], donor=p["donor"], rule=p["genes"]["rule"],
                         score=p["score"], trial=row, post_exchange=[])
            db.execute("INSERT INTO lineages VALUES(?,?,?)", (p["id"], generation, pack(entry)))
        if config.get("branch"):
            save_branch_history(db, generation, {"population": population, "trials": results})
        save(db, state)
    return True


def endurance_order(scored):
    return sorted(scored, key=lambda p: (-p["score"]["ticks_alive"], -p["score"]["comfort"], p["id"]))
