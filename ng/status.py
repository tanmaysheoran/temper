"""CLI status monitor for NeuroGenesis V1 and V2 experiment runs: `python -m ng.status runs/RUN_ID`."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
from pathlib import Path

from .v2.storage import resource_usage


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def print_status(run_dir: Path) -> None:
    run_dir = run_dir.resolve()
    if not run_dir.exists() or not (run_dir / "study.sqlite").exists():
        raise SystemExit(f"Run directory or study.sqlite not found: {run_dir}")

    pid_file = run_dir / "runner.pid"
    pid_info = "none"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            pid_info = f"{pid} ({'RUNNING' if _pid_alive(pid) else 'STOPPED'})"
        except ValueError:
            pid_info = "invalid"

    res = resource_usage(run_dir)
    with contextlib.closing(sqlite3.connect((run_dir / "study.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        meta = {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT key, value FROM meta")}
        is_v2 = meta.get("version") == "v2"
        print(f"Run ID       : {run_dir.name}")
        print(f"Version      : {'V2' if is_v2 else 'V1'}")
        print(f"Process PID  : {pid_info}")
        print(f"Disk / RAM   : run={res['run_disk_mib']:.1f} MiB | free={res['disk_free_gib']:.1f} GiB | host_ram={res['ram_used_pct']:.1f}%")
        if is_v2:
            rows = db.execute(
                """SELECT seed_run, COUNT(*) AS gens, MAX(curriculum_level) AS curr,
                          MAX(best) AS top_fit, MAX(val_fitness) AS top_val,
                          MAX(val_l1_success) AS top_l1, MAX(val_oneshot) AS top_l2,
                          MAX(val_delayed) AS top_l4, SUM(seconds) AS total_s
                   FROM generations GROUP BY seed_run ORDER BY seed_run"""
            ).fetchall()
            n_ind = db.execute("SELECT COUNT(*) FROM individuals").fetchone()[0]
            print(f"Evaluations  : {n_ind} individuals across {sum(r['gens'] for r in rows)} seed-generations")
            print("\nSeed | Gens | Curr | Top Fit | Top Val | Val L1 | Val L2 | Val L4 | Time (m)")
            print("-----+------+------+---------+---------+--------+--------+--------+---------")
            for r in rows:
                print(
                    f"  {r['seed_run']:2d} | {r['gens']:4d} |  C{r['curr']}  | "
                    f"{r['top_fit']:.4f}  | {r['top_val']:.4f}  | {r['top_l1']*100:5.1f}% | "
                    f"{r['top_l2']*100:5.1f}% | {r['top_l4']*100:5.1f}% | {r['total_s']/60.0:7.1f}"
                )
            s6 = meta.get("stage6_summary")
            if s6:
                print(f"\nStage 6 Eval : COMPLETE ({s6.get('total_held_out_episodes')} locked episodes, {s6.get('seconds', 0):.1f}s)")
            latest_prog = run_dir / "progress" / "latest.md"
            if latest_prog.exists():
                print(f"Progress log : {latest_prog}")
        else:
            n_g = db.execute("SELECT COUNT(*) FROM generations").fetchone()[0]
            n_i = db.execute("SELECT COUNT(*) FROM individuals").fetchone()[0]
            n_e = db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            print(f"V1 Progress  : {n_g} gens | {n_i} individuals | {n_e} episodes")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path, help="Path to a NeuroGenesis run directory")
    args = p.parse_args(argv)
    print_status(args.run_dir)


if __name__ == "__main__":
    main()
