"""End-to-end NeuroGenesis study runner with preflight budgeting and resume support."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .baselines import ABLATIONS, MODELS
from .evaluate import evaluate, task
from .evolution import run_evolution, sanitize_genome
from .model import DEFAULT_GENOME
from .probes import LEVELS
from .robustness import run_study as run_robustness
from .store import ROOT, atomic_json, connect, derive, dump, initialize

LOCAL_RULES = ("hebbian", "stdp", "rstdp", "three_factor", "homeostatic")
PROBE_MODELS = (
    "evolved", "fast_slow", "fast", "lookup",
    "no_fast", "no_replay", "no_eligibility",
    "no_reward", "no_recurrence", "no_structural", "no_inhibition",
)
POLICY_TRANSFER_MODELS = ("random", "tabular", "ann", "stdp", "rstdp")


def _run_batch(tasks: list[dict], workers: int, db, label: str) -> list[dict]:
    if not tasks:
        return []
    t0 = time.perf_counter()
    if workers <= 1 or len(tasks) <= 2:
        rows = [evaluate(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(evaluate, tasks, chunksize=max(1, len(tasks) // (workers * 3))))
    cols = ("id", "phase", "experiment", "model", "seed", "level", "agent_seed",
            "group_id", "gen", "individual", "genome", "flags", "room_config",
            "metrics", "artifact", "seconds")
    sql = "INSERT OR REPLACE INTO episodes VALUES(" + ",".join("?" for _ in cols) + ")"
    db.executemany(sql, [tuple(r[c] for c in cols) for r in rows])
    db.commit()
    print(f"[{label}] {len(rows)} episodes in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def estimate_storage_bytes(cfg: dict, search_only: bool) -> int:
    """Conservative upper-bound preflight storage estimate (bytes)."""
    indiv = min(int(cfg["population"]) * int(cfg["generations"]), int(cfg.get("individual_budget", 10**9)))
    search_eps = indiv * (int(cfg.get("train_reps", 2)) + 4) + int(cfg["generations"]) * 20
    if search_only:
        total_eps = search_eps
    else:
        test_b = int(cfg["test_groups"]) * int(cfg["episodes_per_group"]) * (len(MODELS) + len(ABLATIONS) + 4)
        probe_levels = sum(len(v) for v in LEVELS.values())
        test_probes = int(cfg["probe_seeds"]) * probe_levels * len(PROBE_MODELS) + int(cfg["probe_seeds"]) * len(POLICY_TRANSFER_MODELS)
        control_eps = 60
        total_eps = search_eps + test_b + test_probes + control_eps
    # ~42 KiB compressed per episode (initial + trajectory + final + sqlite row) + exemplar neural trace margin.
    return int(total_eps * 44_000 + 25 * 1024 * 1024)


def _existing_ids(db) -> set[str]:
    return {r[0] for r in db.execute("SELECT id FROM episodes")}


def _filter_done(tasks: list[dict], done: set[str]) -> list[dict]:
    return [t for t in tasks if t["id"] not in done]


def run_held_out_suite(root: Path, cfg: dict, champion: dict) -> None:
    """Evaluate all baselines, local rules, probes A-H, ablations, and weight inheritance on held-out test splits."""
    workers = int(cfg.get("workers", 4))
    groups = int(cfg["test_groups"])
    per_group = int(cfg["episodes_per_group"])
    probe_seeds = int(cfg["probe_seeds"])
    champ_g = sanitize_genome(champion["genome"])
    base_g = sanitize_genome(DEFAULT_GENOME)

    with contextlib.closing(connect(root)) as db:
        done = _existing_ids(db)

        # 1. Held-out Experiment B across 10 baselines (100 episodes each across 10 independent seed groups).
        b_tasks = []
        for model in MODELS:
            g = champ_g if model == "evolved" else base_g
            for grp in range(groups):
                for ep in range(per_group):
                    seed = derive("test_B", grp, ep)
                    rec_every = 1 if (cfg.get("record_exemplar", True) and grp == 0 and ep == 0
                                      and model in ("evolved", "fast_slow", "stdp", "rstdp")) else 0
                    b_tasks.append(task(
                        root, cfg, "test", "B", model, seed, group=grp, level=0,
                        genome=g, agent_seed=derive("test_B_brain", grp, ep),
                        record_every=rec_every,
                    ))
        # Also include the remaining local learning rules (hebbian, three_factor, homeostatic) on the same 100 rooms.
        for rule in LOCAL_RULES:
            if rule in MODELS:
                continue
            for grp in range(groups):
                for ep in range(per_group):
                    seed = derive("test_B", grp, ep)
                    b_tasks.append(task(
                        root, cfg, "test", "B", rule, seed, group=grp, level=0,
                        genome=base_g, agent_seed=derive("test_B_brain", grp, ep),
                    ))
        _run_batch(_filter_done(b_tasks, done), workers, db, "test-B-baselines")

        # 2. Held-out Ablation Studies on Experiment B (paired across the exact same 100 test rooms).
        ablation_tasks = []
        ablation_names = (*ABLATIONS.keys(), "no_evolution")
        for abl in ablation_names:
            g = base_g if abl == "no_evolution" else champ_g
            for grp in range(groups):
                for ep in range(per_group):
                    seed = derive("test_B", grp, ep)
                    ablation_tasks.append(task(
                        root, cfg, "test", "B", abl, seed, group=grp, level=0,
                        genome=g, agent_seed=derive("test_B_brain", grp, ep),
                    ))
        _run_batch(_filter_done(ablation_tasks, done), workers, db, "test-B-ablations")

        # 3. Held-out Probes A, C, D, E, F, G, H across independent seed groups.
        probe_tasks = []
        for letter, levels in LEVELS.items():
            for level in levels:
                for model in PROBE_MODELS:
                    g = base_g if model in ("fast_slow", "fast", "lookup") else champ_g
                    for s_idx in range(probe_seeds):
                        grp = s_idx % groups
                        seed = derive("test_probe", letter, level, s_idx)
                        probe_tasks.append(task(
                            root, cfg, "test", letter, model, seed, group=grp, level=level,
                            genome=g, agent_seed=derive("test_probe_brain", letter, level, s_idx),
                        ))
            if letter == "C":
                for model in POLICY_TRANSFER_MODELS:
                    for s_idx in range(probe_seeds):
                        grp = s_idx % groups
                        seed = derive("test_probe", letter, 1, s_idx)
                        probe_tasks.append(task(
                            root, cfg, "test", letter, model, seed, group=grp, level=1,
                            genome=base_g, agent_seed=derive("test_probe_brain", letter, 1, s_idx),
                        ))
        _run_batch(_filter_done(probe_tasks, done), workers, db, "test-probes-A-H")

        # 4. Explicitly labelled weight-inheritance condition (Lamarckian vs circuit-only vs fresh offspring).
        donor_task = task(
            root, cfg, "development", "B", "donor_parent", derive("donor_room", 0),
            group=0, level=0, genome=champ_g, agent_seed=derive("donor_brain", 0),
        )
        donor_rows = _run_batch(_filter_done([donor_task], done), 1, db, "control-donor")
        if donor_rows:
            donor_art = root / donor_rows[0]["artifact"]
        else:
            row = db.execute("SELECT artifact FROM episodes WHERE id=?", (donor_task["id"],)).fetchone()
            donor_art = root / row["artifact"]
        donor_final = str(donor_art.with_name(donor_art.stem + ".final.npz"))
        circuit_keys = ("c_pre", "c_post", "c_initial_weight", "c_weight", "c_delay",
                        "c_excitatory", "c_min_weight", "c_max_weight",
                        "c_plasticity_rate", "c_decay_rate")
        inherit_tasks = []
        n_inherit = max(20, groups * 2)
        for idx in range(n_inherit):
            grp = idx % groups
            seed = derive("control_inherit", idx)
            aseed = derive("control_inherit_brain", idx)
            inherit_tasks.append(task(
                root, cfg, "control", "B", "fresh_offspring", seed, group=grp, level=0,
                genome=champ_g, agent_seed=aseed,
            ))
            inherit_tasks.append(task(
                root, cfg, "control", "B", "inherited_circuit_only", seed, group=grp, level=0,
                genome=champ_g, agent_seed=aseed, donor=donor_final, donor_keys=circuit_keys,
            ))
            inherit_tasks.append(task(
                root, cfg, "control", "B", "inherited_weights", seed, group=grp, level=0,
                genome=champ_g, agent_seed=aseed, donor=donor_final,
            ))
        _run_batch(_filter_done(inherit_tasks, done), workers, db, "control-inheritance")


def main(argv: list[str] | None = None) -> Path:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/study.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--resume", type=Path, default=None, help="Resume an existing study run directory.")
    parser.add_argument("--population", type=int, default=None)
    parser.add_argument("--mutation", type=float, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--individual-budget", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args(argv)

    # Seamless dispatch to NeuroGenesis V2 when config is V2 YAML/JSON or resuming a V2 run!
    is_v2 = False
    if args.resume is not None:
        ck_cfg_path = args.resume.resolve() / "config.json"
        if ck_cfg_path.exists():
            raw_c = json.loads(ck_cfg_path.read_text())
            is_v2 = raw_c.get("version") == "v2"
    elif args.config is not None:
        if args.config.suffix.lower() in (".yaml", ".yml"):
            is_v2 = True
        elif args.config.exists():
            raw_c = json.loads(args.config.read_text())
            is_v2 = raw_c.get("version") == "v2"

    if is_v2:
        from .v2.runner import run_v2_study
        overrides = {
            "population": args.population,
            "mutation_rate": args.mutation,
            "max_generations": args.generations,
            "workers": args.workers,
            "seed": args.seed,
            "search_only": True if args.search_only else None,
        }
        return run_v2_study(
            config_path=args.config if args.resume is None else None,
            resume_dir=args.resume,
            output_root=args.output,
            overrides=overrides,
            skip_report=args.skip_report,
        )

    if args.resume is not None:
        root = args.resume.resolve()
        cfg = json.loads((root / "config.json").read_text())
        resuming = True
    else:
        cfg = json.loads(args.config.read_text())
        resuming = False

    for field, attr in (
        ("population", "population"), ("mutation", "mutation"),
        ("generations", "generations"), ("individual_budget", "individual_budget"),
        ("workers", "workers"), ("seed", "seed"),
    ):
        val = getattr(args, attr)
        if val is not None:
            cfg[field] = val

    if not resuming:
        est = estimate_storage_bytes(cfg, args.search_only)
        args.output.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(args.output).free
        print(f"Preflight: ~{est / 2**20:.1f} MiB estimated; {free / 2**20:.0f} MiB free.", flush=True)
        if est > free:
            raise OSError("Insufficient free disk space for configured NeuroGenesis study")
        tag = "search-" if args.search_only else "study-"
        root = (args.output / (tag + uuid.uuid4().hex)).resolve()
        initialize(root, cfg)
    else:
        atomic_json(root / "config.json", cfg)

    t0 = time.perf_counter()
    evo = run_evolution(root, cfg, resume=resuming)
    with contextlib.closing(connect(root)) as db:
        db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("evolution_summary", dump(evo)))
        db.commit()
    print(
        f"[evolution] done: reason={evo['stopped_reason']} evaluated={evo['individuals_evaluated']} "
        f"champion={evo['champion']['id']} val={evo['champion']['validation_score']:.4f}",
        flush=True,
    )

    if not args.search_only:
        run_held_out_suite(root, cfg, evo["champion"])
        robustness_dir = None
        if not args.skip_robustness:
            robustness_dir = run_robustness(root, seeds=24, genome=evo["champion"]["genome"])
            with contextlib.closing(connect(root)) as db:
                db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)",
                           ("robustness_run", dump(str(robustness_dir.relative_to(root)))))
                db.commit()
        with contextlib.closing(connect(root)) as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)",
                       ("total_seconds", dump(time.perf_counter() - t0)))
            db.commit()
        if not args.skip_report:
            from .report import generate
            generate(root, ROOT / "reports")
            generate(root, root / "report")

    print(f"Study directory: {root}", flush=True)
    return root


if __name__ == "__main__":
    main()
