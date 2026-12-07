"""Read-only live progress for an existing v3 run."""

import json
import os
import sys
import time
from contextlib import closing

from .evolution import connect
from .run import read


def duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def render(path, status, latest, final_minutes, now):
    label = status["status"]
    phase = {"training": "Training", "final": "Held-out evaluation", "complete": "Complete"}[status["phase"]]
    deadline = status["deadline"]
    active = label in ("running", "evaluating")
    clock = now if active else status["updated"]
    elapsed = clock - status["started"]
    mastered = ", ".join(map(str, status["mastered"])) or "none yet"
    rows = [f"Temper v3  |  {path}", f"{phase}  |  {label.capitalize()}  |  PID {status['pid']}", ""]
    if deadline is None:
        rows.extend(("Open-ended training · stage 4 endurance enabled" if status.get("stage_count") == 4 else "Training until stage 3 mastery", f"Elapsed {duration(elapsed)}"))
    else:
        fraction = min(1, max(0, elapsed / (deadline - status["started"])))
        filled = int(fraction * 24)
        bar = "#" * filled + "-" * (24 - filled)
        rows.extend((f"Time budget [{bar}] {fraction:.1%} used",
                     f"Elapsed {duration(elapsed)}  |  Deadline {status['deadline_at']}",
                     f"Time to deadline {duration(deadline - clock)}"))
        if active and status["phase"] == "training":
            rows.append(f"Training time left {duration(deadline - 60 * final_minutes - now)}")
    rows.extend((
        "",
        f"Completed generations {status['generation']:,}  |  Stage {status['stage']}/{status.get('stage_count', 3)}  |  Mastered {mastered}",
        f"Held-out batches {status['final_batches']:,}",
    ))
    best = status.get("endurance_best")
    if best:
        rows.append(f"Longest observed: {best['ticks_alive']:,} ticks alive | {best['id']} | Generation {best['generation']:,}")
    if status["final_batches"]:
        rows.append(f"Last held-out batch {status['last_final_seconds']:.1f}s")
    if latest:
        score = latest["score"]
        if latest.get("stage") == 4:
            rows.extend((
                f"Last completed generation {status['generation']-1:,}  |  Elite {latest['elite']}",
                f"Survived {score['ticks_alive']:,} ticks  |  100-tick target "
                f"{'met' if score['ticks_alive'] >= 100 else 'missed'}  |  Comfort {score['comfort']:.1%}",
            ))
        else:
            rows.extend((
            f"Last generation {latest['seconds']:.1f}s  |  Elite {latest['elite']}",
            f"Elite survival {score['survival']:.1%}  |  Comfort {score['comfort']:.1%}"
            f"  |  Mean excursion {score['excursion']:.2f} °C",
        ))
    front = status["validation_front"]
    front_label = "Stages 1–3 validation front" if status["stage"] == 4 else "Validation front"
    rows.append(f"{front_label} ({len(front)})")
    rows.extend(f"  {', '.join(front[i:i + 4])}" for i in range(0, len(front), 4))
    if active:
        rows.extend(("", f"Last update {duration(now - status['updated'])} ago  |  Ctrl+C closes this view"))
    return "\n".join(rows)


def branch_status(path):
    manifest = read(path / "branches.json")
    entries = []
    for name in manifest["branches"]:
        directory = path / "branches" / name
        status = read(directory / "status.json")
        with closing(connect(directory, readonly=True)) as db:
            row = db.execute("SELECT summary FROM generations WHERE generation=?",
                             (status["generation"] - 1,)).fetchone()
        entries.append(dict(name=name, status=status, last_generation=json.loads(row[0]) if row else None))
    return dict(fork_generation=manifest["fork_generation"], branches=entries)


def watch_branches(path):
    terminal = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    previous = None
    try:
        while True:
            snapshot = branch_status(path)
            rows = [f"Temper v3 | {path} | independent branches",
                    f"Shared checkpoint: {snapshot['fork_generation']:,} completed generations", ""]
            for entry in snapshot["branches"]:
                status = entry["status"]
                elapsed = duration(time.time() - status["updated"])
                rows.append(f"{entry['name']}  |  {status['status']}  |  PID {status['pid']}  |  "
                            f"{status['generation']:,} completed  |  stage {status['stage']}/4  |  "
                            f"mastered {status['mastered']}  |  updated {elapsed} ago")
                last = entry["last_generation"]
                if last:
                    rows.append(f"  Last completed elite {last['elite']}  |  "
                                f"survival {last['score']['survival']:.1%}  |  comfort {last['score']['comfort']:.1%}")
                best = status.get("endurance_best")
                if best:
                    rows.append(f"  Stage 4 record {best['ticks_alive']:,} ticks | {best['id']}")
            if terminal or snapshot != previous:
                print(("\x1b[H\x1b[J" if terminal else "") + "\n".join(rows), flush=True)
            if all(entry["status"]["status"] in ("paused", "complete", "failed") for entry in snapshot["branches"]):
                return 0
            previous = snapshot
            time.sleep(1)
    except KeyboardInterrupt:
        return 0


def watch(path):
    if (path / "branches.json").exists():
        return watch_branches(path)
    terminal = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    final_minutes = read(path / "config.json")["final_minutes"]
    previous = None
    latest = None
    try:
        while True:
            status = read(path / "status.json")
            if status["generation"] and (previous is None or status["generation"] != previous["generation"]):
                # The database may already contain the next generation when we read this snapshot.
                with closing(connect(path, readonly=True)) as db:
                    row = db.execute("SELECT summary FROM generations WHERE generation = ?",
                                     (status["generation"] - 1,)).fetchone()
                latest = json.loads(row[0]) if row else None
            if terminal or status != previous:
                prefix = "\x1b[H\x1b[J" if terminal else "\n" if previous is not None else ""
                print(prefix + render(path, status, latest, final_minutes, time.time()), flush=True)
            if status["status"] in ("complete", "paused", "failed"):
                return 0
            previous = status
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
